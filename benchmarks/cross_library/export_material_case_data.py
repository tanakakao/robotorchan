"""Compatibility entry point for the case study runner."""

from case_studies.export_material_case_data import (
    ELEMENTS,
    SOURCES,
    descriptor_table,
    main,
    measured_table,
    source_file,
    supercon_data,
    titanium_data,
)

__all__ = [
    "ELEMENTS",
    "SOURCES",
    "descriptor_table",
    "main",
    "measured_table",
    "source_file",
    "supercon_data",
    "titanium_data",
]


if __name__ == "__main__":
    main()
