"""Compatibility entry point for the active learning report."""

from active_learning.active_learning_multiclass_report import (
    METRICS,
    classification_metrics,
    combine,
    design,
    distribution,
    learner,
    main,
    replay,
    write_csv,
)

__all__ = [
    "METRICS",
    "classification_metrics",
    "combine",
    "design",
    "distribution",
    "learner",
    "main",
    "replay",
    "write_csv",
]


if __name__ == "__main__":
    main()
