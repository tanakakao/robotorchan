"""Compatibility entry point for the case study benchmark."""

if __package__:
    from .case_studies.materials_comparison import (
        BUDGET,
        DIRECTIONS,
        ELEMENTS,
        FIT_MAXITER,
        INITIAL,
        MC_SAMPLES,
        METHODS,
        RAW_REFERENCE,
        SCALE,
        SOURCES,
        Catalog,
        choose,
        fit,
        indicator,
        load_catalog,
        main,
        normalized_targets,
        source_file,
        supercon_data,
        titanium_data,
        trial,
    )
else:
    from case_studies.materials_comparison import (
        BUDGET,
        DIRECTIONS,
        ELEMENTS,
        FIT_MAXITER,
        INITIAL,
        MC_SAMPLES,
        METHODS,
        RAW_REFERENCE,
        SCALE,
        SOURCES,
        Catalog,
        choose,
        fit,
        indicator,
        load_catalog,
        main,
        normalized_targets,
        source_file,
        supercon_data,
        titanium_data,
        trial,
    )

__all__ = [
    "BUDGET",
    "DIRECTIONS",
    "ELEMENTS",
    "FIT_MAXITER",
    "INITIAL",
    "MC_SAMPLES",
    "METHODS",
    "RAW_REFERENCE",
    "SCALE",
    "SOURCES",
    "Catalog",
    "choose",
    "fit",
    "indicator",
    "load_catalog",
    "main",
    "normalized_targets",
    "source_file",
    "supercon_data",
    "titanium_data",
    "trial",
]


if __name__ == "__main__":
    main()
