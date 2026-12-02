"""Compatibility entry point for the case study benchmark."""

if __package__:
    from .case_studies.binary_quality_constraint import (
        BUDGET,
        EPOCHS,
        INITIAL,
        MAXITER,
        METHODS,
        SOURCES,
        TREES,
        binary_scores,
        botorch_scores,
        fit_classification_gp,
        initial_ids,
        load_pool,
        main,
        trial,
    )
else:
    from case_studies.binary_quality_constraint import (
        BUDGET,
        EPOCHS,
        INITIAL,
        MAXITER,
        METHODS,
        SOURCES,
        TREES,
        binary_scores,
        botorch_scores,
        fit_classification_gp,
        initial_ids,
        load_pool,
        main,
        trial,
    )

__all__ = [
    "BUDGET",
    "EPOCHS",
    "INITIAL",
    "MAXITER",
    "METHODS",
    "SOURCES",
    "TREES",
    "binary_scores",
    "botorch_scores",
    "fit_classification_gp",
    "initial_ids",
    "load_pool",
    "main",
    "trial",
]


if __name__ == "__main__":
    main()
