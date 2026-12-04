"""Compatibility entry point for the case study benchmark."""

if __package__:
    from .case_studies.materials_cost_comparison import (
        COSTS,
        FULL_EQUIVALENTS,
        INITIAL,
        MASKS,
        METHODS,
        NOISE,
        SOURCES,
        actions,
        choose_epig,
        fit,
        initial_ids,
        load_catalog,
        main,
        models_for,
        normalized_targets,
        portfolio,
        trial,
    )
else:
    from case_studies.materials_cost_comparison import (
        COSTS,
        FULL_EQUIVALENTS,
        INITIAL,
        MASKS,
        METHODS,
        NOISE,
        SOURCES,
        actions,
        choose_epig,
        fit,
        initial_ids,
        load_catalog,
        main,
        models_for,
        normalized_targets,
        portfolio,
        trial,
    )

__all__ = [
    "COSTS",
    "FULL_EQUIVALENTS",
    "INITIAL",
    "MASKS",
    "METHODS",
    "NOISE",
    "SOURCES",
    "actions",
    "choose_epig",
    "fit",
    "initial_ids",
    "load_catalog",
    "main",
    "models_for",
    "normalized_targets",
    "portfolio",
    "trial",
]


if __name__ == "__main__":
    main()
