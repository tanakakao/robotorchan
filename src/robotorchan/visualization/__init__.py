"""Optional visualization helpers with native backend return objects."""

from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._field import FieldPlotData, render_field
from robotorchan.visualization._gp import (
    plot_covariance,
    plot_kernel,
    plot_posterior,
    plot_posterior_samples,
    plot_prediction_surface,
    plot_uncertainty,
    prepare_covariance_data,
    prepare_kernel_data,
    prepare_posterior_data,
    prepare_posterior_samples_data,
    prepare_prediction_surface_data,
)
from robotorchan.visualization._render import PlotStyle, render_plot

__all__ = [
    "FieldPlotData",
    "PlotData",
    "PlotSeries",
    "PlotStyle",
    "plot_covariance",
    "plot_kernel",
    "plot_posterior",
    "plot_posterior_samples",
    "plot_prediction_surface",
    "plot_uncertainty",
    "prepare_covariance_data",
    "prepare_kernel_data",
    "prepare_posterior_data",
    "prepare_posterior_samples_data",
    "prepare_prediction_surface_data",
    "render_field",
    "render_plot",
]
