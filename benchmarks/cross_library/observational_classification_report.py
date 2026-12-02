"""Compatibility entry point for the case studies report."""

from case_studies.observational_classification_report import (
    BATCH,
    CONTRASTS,
    INITIAL_PER_CLASS,
    LABELS,
    METHODS,
    METRICS,
    ROUNDS,
    TASKS,
    distribution,
    draw,
    load,
    main,
    read_trials,
    summarize,
    write_csv,
)

__all__ = [
    "BATCH",
    "CONTRASTS",
    "INITIAL_PER_CLASS",
    "LABELS",
    "METHODS",
    "METRICS",
    "ROUNDS",
    "TASKS",
    "distribution",
    "draw",
    "load",
    "main",
    "read_trials",
    "summarize",
    "write_csv",
]


if __name__ == "__main__":
    main()
