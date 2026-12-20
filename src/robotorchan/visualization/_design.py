"""Bayesian experimental design diagnostics using existing information utilities."""

from __future__ import annotations

import torch
from torch import Tensor

from robotorchan.acquisition.active_learning.parameter_design import (
    gaussian_parameter_information_gain,
    gaussian_parameter_posterior_covariance,
)
from robotorchan.visualization._acquisition import _evaluate
from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._field import FieldPlotData, render_field
from robotorchan.visualization._gp import _vector
from robotorchan.visualization._render import render_plot


def prepare_design_scores_data(acquisition, designs: Tensor, *, enable_grad=False, criterion=None):
    """Compare joint experimental designs, not independent candidate utilities.

    Designs are n_designs by q by d. Scores remain in the native criterion
    units, including any log transform or cost weighting.
    """
    scores = _evaluate(acquisition, designs, enable_grad=enable_grad)
    name = type(acquisition).__name__ if criterion is None else criterion
    axis = tuple(float(i) for i in range(len(designs)))
    return PlotData(
        (PlotSeries(name, axis, _vector(scores), kind="scatter"),),
        f"Experimental design comparison (q={designs.shape[-2]})",
        "Design index",
        name,
    )


def plot_design_scores(acquisition=None, designs=None, *, data=None, **kwargs):
    """Render joint design criteria using native acquisition values."""
    preparation = {}
    for key in ("enable_grad", "criterion"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if acquisition is None or designs is None:
            raise ValueError("Provide acquisition and designs, or prepared data.")
        data = prepare_design_scores_data(acquisition, designs, **preparation)
    elif acquisition is not None or designs is not None or preparation:
        raise ValueError("Prepared data cannot be combined with designs.")
    return render_plot(data, **kwargs)


@torch.no_grad()
def prepare_parameter_information_data(
    sensitivity: Tensor,
    parameter_covariance: Tensor,
    observation_covariance: Tensor,
):
    """Compare joint linear-Gaussian information gain over explicit designs.

    Sensitivities have shape n_designs by q by p. Observation covariance
    may be shared or design-specific, and includes conditional noise.
    """
    if sensitivity.ndim != 3 or not len(sensitivity):
        raise ValueError("Expected sensitivity of shape n_designs by q by p.")
    scores = gaussian_parameter_information_gain(
        sensitivity, parameter_covariance, observation_covariance
    )
    if scores.shape != (len(sensitivity),):
        raise ValueError("Expected one information gain per design.")
    axis = tuple(float(i) for i in range(len(sensitivity)))
    return PlotData(
        (PlotSeries("Information gain", axis, _vector(scores), kind="scatter"),),
        "Gaussian parameter information gain",
        "Design index",
        "Information gain (nats)",
    )


def plot_parameter_information(
    sensitivity=None, parameter_covariance=None, observation_covariance=None, *, data=None, **kwargs
):
    """Render native Gaussian parameter information gain for each design."""
    inputs = (sensitivity, parameter_covariance, observation_covariance)
    if data is None:
        if any(v is None for v in inputs):
            raise ValueError("Provide sensitivities and covariances, or prepared data.")
        data = prepare_parameter_information_data(*inputs)
    elif any(v is not None for v in inputs):
        raise ValueError("Prepared data cannot be combined with covariance inputs.")
    return render_plot(data, **kwargs)


@torch.no_grad()
def prepare_parameter_uncertainty_data(
    sensitivity: Tensor,
    parameter_covariance: Tensor,
    observation_covariance: Tensor,
    *,
    statistic="variance",
):
    """Compare prior and predicted posterior parameter uncertainty for one design.

    This is an outcome-independent linear-Gaussian covariance update, not
    realized uncertainty after observing actual nonlinear experimental data.
    """
    if sensitivity.ndim != 2 or observation_covariance.ndim != 2:
        raise ValueError("Expected one unbatched experimental design.")
    posterior = gaussian_parameter_posterior_covariance(
        sensitivity, parameter_covariance, observation_covariance
    )
    if statistic not in ("variance", "std"):
        raise ValueError("statistic must be variance or std.")
    before = parameter_covariance.diagonal()
    after = posterior.diagonal()
    if statistic == "std":
        before, after = before.sqrt(), after.sqrt()
    axis = tuple(float(i) for i in range(len(before)))
    return PlotData(
        (
            PlotSeries("Prior", axis, _vector(before), kind="scatter"),
            PlotSeries("Predicted posterior", axis, _vector(after), kind="scatter"),
        ),
        "Gaussian parameter uncertainty",
        "Parameter index",
        statistic,
    )


def plot_parameter_uncertainty(
    sensitivity=None, parameter_covariance=None, observation_covariance=None, *, data=None, **kwargs
):
    """Render parameter marginal uncertainty for an explicit design."""
    inputs = (sensitivity, parameter_covariance, observation_covariance)
    preparation = {}
    if "statistic" in kwargs:
        preparation["statistic"] = kwargs.pop("statistic")
    if data is None:
        if any(v is None for v in inputs):
            raise ValueError("Provide sensitivities and covariances, or prepared data.")
        data = prepare_parameter_uncertainty_data(*inputs, **preparation)
    elif any(v is not None for v in inputs) or preparation:
        raise ValueError("Prepared data cannot be combined with covariance inputs.")
    return render_plot(data, **kwargs)


@torch.no_grad()
def prepare_design_covariance_data(
    sensitivity: Tensor,
    parameter_covariance: Tensor,
    observation_covariance: Tensor,
    *,
    statistic="posterior",
):
    """Prepare prior, predicted posterior or signed covariance reduction."""
    if sensitivity.ndim != 2 or observation_covariance.ndim != 2:
        raise ValueError("Expected one unbatched experimental design.")
    posterior = gaussian_parameter_posterior_covariance(
        sensitivity, parameter_covariance, observation_covariance
    )
    if statistic == "prior":
        matrix = parameter_covariance
    elif statistic == "posterior":
        matrix = posterior
    elif statistic == "reduction":
        matrix = parameter_covariance - posterior
    else:
        raise ValueError("statistic must be prior, posterior or reduction.")
    axis = tuple(float(i) for i in range(len(matrix)))
    return FieldPlotData(
        axis,
        axis,
        tuple(_vector(row) for row in matrix),
        f"Parameter covariance: {statistic}",
        "Parameter index",
        "Parameter index",
        "Covariance",
    )


def plot_design_covariance(
    sensitivity=None, parameter_covariance=None, observation_covariance=None, *, data=None, **kwargs
):
    """Render native Gaussian design covariance as a matrix heatmap."""
    inputs = (sensitivity, parameter_covariance, observation_covariance)
    preparation = {}
    if "statistic" in kwargs:
        preparation["statistic"] = kwargs.pop("statistic")
    if data is None:
        if any(v is None for v in inputs):
            raise ValueError("Provide sensitivities and covariances, or prepared data.")
        data = prepare_design_covariance_data(*inputs, **preparation)
    elif any(v is not None for v in inputs) or preparation:
        raise ValueError("Prepared data cannot be combined with covariance inputs.")
    kind = kwargs.pop("kind", "heatmap")
    if kind != "heatmap":
        raise ValueError("Parameter covariance requires a heatmap.")
    return render_field(data, kind=kind, **kwargs)
