"""Compatibility entry point for the advanced BO benchmark."""

from advanced_bo.combinatorial_comparison import DIMENSIONS, INITIAL, STEPS, main, run

__all__ = ["DIMENSIONS", "INITIAL", "STEPS", "main", "run"]


if __name__ == "__main__":
    main()
