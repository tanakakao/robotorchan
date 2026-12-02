"""Compatibility entry point for the case study runner."""

from case_studies.observational_classification import (
    BATCH,
    INITIAL_PER_CLASS,
    METHODS,
    ROUNDS,
    SOURCES,
    TASKS,
    UCI,
    classification_metrics,
    fit_classification_gp,
    load,
    main,
    predictions,
    trial,
)

__all__ = [
    "BATCH",
    "INITIAL_PER_CLASS",
    "METHODS",
    "ROUNDS",
    "SOURCES",
    "TASKS",
    "UCI",
    "classification_metrics",
    "fit_classification_gp",
    "load",
    "main",
    "predictions",
    "trial",
]


if __name__ == "__main__":
    main()
