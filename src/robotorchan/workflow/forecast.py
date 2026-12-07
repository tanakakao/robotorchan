"""Unified entry point for existing fitted-model temporal forecasts."""

from collections.abc import Callable
from typing import Any

from robotorchan.temporal.classification_forecast import (
    ClassificationForecastResult,
    classification_forecast,
)
from robotorchan.temporal.classification_multitask import multitask_classification_forecast
from robotorchan.temporal.classification_recursive import recursive_classification_forecast
from robotorchan.temporal.classification_scenarios import (
    recursive_scenario_classification_forecast,
    scenario_classification_forecast,
)
from robotorchan.temporal.forecast import (
    ForecastResult,
    direct_forecast,
    joint_forecast,
    scenario_forecast,
)
from robotorchan.temporal.forecast_scenarios import recursive_scenario_forecast
from robotorchan.temporal.recursive_forecast import recursive_forecast


def forecast(
    model: Any,
    /,
    *args: Any,
    method: str = "joint",
    **kwargs: Any,
) -> ForecastResult | ClassificationForecastResult:
    """Run a native forecast without an acquisition, optimizer or Study.

    The model must already be fitted using data available at the origin.
    The caller supplies future features known or hypothesized at that origin.
    Each method preserves its original arguments, results and uncertainty
    semantics; no method is inferred from the model name or output shape.
    """
    methods: dict[str, Callable[..., ForecastResult | ClassificationForecastResult]] = {
        "joint": joint_forecast,
        "direct": direct_forecast,
        "recursive": recursive_forecast,
        "scenario": scenario_forecast,
        "recursive_scenario": recursive_scenario_forecast,
        "classification": classification_forecast,
        "classification_recursive": recursive_classification_forecast,
        "classification_scenario": scenario_classification_forecast,
        "classification_recursive_scenario": recursive_scenario_classification_forecast,
        "classification_multitask": multitask_classification_forecast,
    }
    if method not in methods:
        raise ValueError(f"Unknown forecast method {method!r}. Choose from {tuple(methods)}.")
    return methods[method](model, *args, **kwargs)
