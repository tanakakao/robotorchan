"""Compatibility entry point for the surrogates benchmark."""

from surrogates.surrogate_scaling import (
    DESIGN,
    PROFILES,
    SURROGATE_PROFILE,
    TASKS,
    evaluate_model,
    main,
    make_data,
    model_methods,
    peak_rss_mib,
    run_fit,
)

__all__ = [
    "DESIGN",
    "PROFILES",
    "SURROGATE_PROFILE",
    "TASKS",
    "evaluate_model",
    "main",
    "make_data",
    "model_methods",
    "peak_rss_mib",
    "run_fit",
]


if __name__ == "__main__":
    main()
