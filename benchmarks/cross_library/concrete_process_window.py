"""Compatibility entry point for the case study benchmark."""

if __package__:
    from .case_studies.concrete_process_window import (
        BUDGET,
        INITIAL,
        MAXITER,
        METHODS,
        SEEDS,
        SOURCES,
        THRESHOLD,
        WATER_TOLERANCE,
        candidate_window,
        draw,
        fit,
        load_pool,
        main,
        predict,
        read_source,
        replay,
        summarize,
        validate,
    )
else:
    from case_studies.concrete_process_window import (
        BUDGET,
        INITIAL,
        MAXITER,
        METHODS,
        SEEDS,
        SOURCES,
        THRESHOLD,
        WATER_TOLERANCE,
        candidate_window,
        draw,
        fit,
        load_pool,
        main,
        predict,
        read_source,
        replay,
        summarize,
        validate,
    )

__all__ = [
    "BUDGET",
    "INITIAL",
    "MAXITER",
    "METHODS",
    "SEEDS",
    "SOURCES",
    "THRESHOLD",
    "WATER_TOLERANCE",
    "candidate_window",
    "draw",
    "fit",
    "load_pool",
    "main",
    "predict",
    "read_source",
    "replay",
    "summarize",
    "validate",
]


if __name__ == "__main__":
    main()
