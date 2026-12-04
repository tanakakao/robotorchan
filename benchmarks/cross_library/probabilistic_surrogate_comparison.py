"""Compatibility entry point for the surrogates benchmark."""

from surrogates.probabilistic_surrogate_comparison import (
    METHODS,
    SURROGATE_PROFILE,
    TASKS,
    evaluate_model,
    main,
    make_data,
)

__all__ = ["METHODS", "SURROGATE_PROFILE", "TASKS", "evaluate_model", "main", "make_data"]


if __name__ == "__main__":
    main()
