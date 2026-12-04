"""Compatibility entry point for the workflows benchmark."""

from workflows.api_workflow_comparison import (
    ADAPTER_CASES,
    LIBRARIES,
    PACKAGES,
    adapter_case,
    candidate_result,
    classification,
    code_profile,
    custom,
    dataframe_observation,
    expected_error,
    main,
    multifidelity,
    package,
)

__all__ = [
    "ADAPTER_CASES",
    "LIBRARIES",
    "PACKAGES",
    "adapter_case",
    "candidate_result",
    "classification",
    "code_profile",
    "custom",
    "dataframe_observation",
    "expected_error",
    "main",
    "multifidelity",
    "package",
]


if __name__ == "__main__":
    main()
