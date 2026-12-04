"""Compatibility entry point for the surrogates plotting implementation."""

from surrogates.surrogate_scaling_plot import METHODS, SIZES, main, plot

__all__ = ["METHODS", "SIZES", "main", "plot"]


if __name__ == "__main__":
    main()
