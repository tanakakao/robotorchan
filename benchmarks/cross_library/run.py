"""Compatibility entry point for optimization campaigns."""

from optimization.run import (
    DISTRIBUTIONS,
    SCHEMA_VERSION,
    Cell,
    adapter_for,
    c2_dtlz2,
    git_commit,
    initial_design,
    main,
    metrics,
    normal_noise,
    package_version,
    registry,
    run_cell,
    summary_row,
    trial_rng,
)

__all__ = [
    "DISTRIBUTIONS",
    "SCHEMA_VERSION",
    "Cell",
    "adapter_for",
    "c2_dtlz2",
    "git_commit",
    "initial_design",
    "main",
    "metrics",
    "normal_noise",
    "package_version",
    "registry",
    "run_cell",
    "summary_row",
    "trial_rng",
]


if __name__ == "__main__":
    raise SystemExit(main())
