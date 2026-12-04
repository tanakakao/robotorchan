"""Compatibility entry point for the advanced BO benchmark."""

from advanced_bo.preference_context_comparison import (
    GRID_POINTS,
    INITIAL,
    METHODS,
    PREF_FIT,
    ROOT,
    SEARCH,
    STEPS,
    contextual,
    fit,
    fit_context_model,
    main,
    preference,
    preference_model,
    run,
    signature,
    sobol,
)

__all__ = [
    "GRID_POINTS",
    "INITIAL",
    "METHODS",
    "PREF_FIT",
    "ROOT",
    "SEARCH",
    "STEPS",
    "contextual",
    "fit",
    "fit_context_model",
    "main",
    "preference",
    "preference_model",
    "run",
    "signature",
    "sobol",
]


if __name__ == "__main__":
    main()
