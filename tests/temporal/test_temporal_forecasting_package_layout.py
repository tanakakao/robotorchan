"""Forecast extension ownership and canonical export checks."""

from importlib import import_module
from pathlib import Path

import robotorchan.temporal as temporal


def test_temporal_forecasting_ownership_and_exports() -> None:
    root = Path(temporal.__file__).parent
    owners = {
        "forecast": ("forecast", ("ForecastResult", "joint_forecast", "direct_forecast")),
        "forecast_metrics": ("forecasting.metrics", ("ForecastMetrics", "evaluate_forecast")),
        "forecast_scenarios": ("forecasting.scenarios", ("recursive_scenario_forecast",)),
        "forecast_validation": (
            "forecasting.validation",
            ("RollingForecastResult", "rolling_forecast_backtest"),
        ),
        "recursive_forecast": ("forecasting.recursive", ("recursive_forecast",)),
    }
    for old_name, (owner, names) in owners.items():
        if old_name != "forecast":
            assert not (root / f"{old_name}.py").exists()
        module = import_module(f"robotorchan.temporal.{owner}")
        for name in names:
            assert getattr(temporal, name) is getattr(module, name)
