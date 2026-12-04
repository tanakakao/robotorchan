"""Compatibility entry point for the surrogates report."""

from surrogates.surrogate_scaling_report import (
    PRIMARY,
    SPLITS,
    TASKS,
    compare_profiles,
    index_profile,
    main,
    model_methods,
    summarize,
    write_csv,
)

__all__ = [
    "PRIMARY",
    "SPLITS",
    "TASKS",
    "compare_profiles",
    "index_profile",
    "main",
    "model_methods",
    "summarize",
    "write_csv",
]


if __name__ == "__main__":
    main()
