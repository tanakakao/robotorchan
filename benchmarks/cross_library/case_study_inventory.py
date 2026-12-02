"""Compatibility entry point for the case studies benchmark."""

from case_studies.case_study_inventory import (
    FIELDS,
    GROUPS,
    configurations,
    index_trials,
    inventory,
    main,
    read_manifest,
)

__all__ = [
    "FIELDS",
    "GROUPS",
    "configurations",
    "index_trials",
    "inventory",
    "main",
    "read_manifest",
]


if __name__ == "__main__":
    main()
