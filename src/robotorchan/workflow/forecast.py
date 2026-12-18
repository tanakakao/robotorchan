"""Unified entry point for existing fitted-model temporal forecasts."""

from collections.abc import Callable
from typing import Any

from torch import Tensor

from robotorchan.temporal.classification.forecast import (
    ClassificationForecastResult,
    classification_forecast,
)
from robotorchan.temporal.classification.multitask import multitask_classification_forecast
from robotorchan.temporal.classification.recursive import recursive_classification_forecast
from robotorchan.temporal.classification.scenarios import (
    recursive_scenario_classification_forecast,
    scenario_classification_forecast,
)
from robotorchan.temporal.classification.validation import (
    RollingClassificationResult,
    rolling_classification_backtest,
)
from robotorchan.temporal.forecast import (
    ForecastResult,
    direct_forecast,
    joint_forecast,
    scenario_forecast,
)
from robotorchan.temporal.forecasting.recursive import recursive_forecast
from robotorchan.temporal.forecasting.scenarios import recursive_scenario_forecast
from robotorchan.temporal.forecasting.validation import (
    RollingForecastResult,
    rolling_forecast_backtest,
)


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


def backtest_forecast(
    times: Tensor,
    values: Tensor,
    *,
    predictor: Callable[[Tensor, Tensor, Tensor], ForecastResult | ClassificationForecastResult],
    observation_kind: str = "regression",
    **kwargs: Any,
) -> RollingForecastResult | RollingClassificationResult:
    """Evaluate forecasts at successive origins using native backtesting.

    The predictor receives historical times, values masked by availability,
    and scheduled target times. Fit or update the model and any preprocessing
    inside the predictor; the workflow cannot inspect externally captured data.
    Regression returns trajectory metrics; categorical results retain class
    probabilities. Ordinal forecasts enable ranked probability scoring.
    """
    if observation_kind == "regression":
        return rolling_forecast_backtest(times, values, predictor=predictor, **kwargs)
    if observation_kind not in ("binary", "multiclass", "ordinal"):
        raise ValueError("Unknown forecast observation kind")
    if "ordinal" in kwargs:
        raise ValueError("Set observation_kind rather than ordinal")
    if observation_kind == "binary":
        classes = kwargs.setdefault("num_classes", 2)
        if classes != 2:
            raise ValueError("Binary forecasts require two classes")
    return rolling_classification_backtest(
        times, values, predictor=predictor, ordinal=observation_kind == "ordinal", **kwargs
    )
