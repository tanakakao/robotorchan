"""Compatibility entry point for the case study benchmark."""

if __package__:
    from .case_studies.real_data_learning_comparison import (
        CATALOG_SIZE,
        CLASSES,
        COMPONENTS,
        DESIGN_SEED,
        EPOCHS,
        FIT_MAXITER,
        METHODS,
        SETTINGS,
        SOURCES,
        bo_scores,
        classification_metrics,
        descriptor_table,
        design,
        load,
        main,
        steel_step,
        trial,
    )
else:
    from case_studies.real_data_learning_comparison import (
        CATALOG_SIZE,
        CLASSES,
        COMPONENTS,
        DESIGN_SEED,
        EPOCHS,
        FIT_MAXITER,
        METHODS,
        SETTINGS,
        SOURCES,
        bo_scores,
        classification_metrics,
        descriptor_table,
        design,
        load,
        main,
        steel_step,
        trial,
    )

__all__ = [
    "CATALOG_SIZE",
    "CLASSES",
    "COMPONENTS",
    "DESIGN_SEED",
    "EPOCHS",
    "FIT_MAXITER",
    "METHODS",
    "SETTINGS",
    "SOURCES",
    "bo_scores",
    "classification_metrics",
    "descriptor_table",
    "design",
    "load",
    "main",
    "steel_step",
    "trial",
]


if __name__ == "__main__":
    main()
