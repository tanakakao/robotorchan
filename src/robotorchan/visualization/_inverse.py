"""Posterior dependence, predictive checks and likelihood tempering diagnostics."""

from __future__ import annotations

import torch
from torch import Tensor

from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._field import FieldPlotData, render_field
from robotorchan.visualization._gp import _vector
from robotorchan.visualization._history import _axis
from robotorchan.visualization._physics import _parameter, _posterior_draws
from robotorchan.visualization._render import render_plot


def prepare_parameter_pair_data(samples, *, parameters=(0, 1), bins=None):
    """Retain joint draws per chain or bin probability mass on a square grid.

    Pass [draw, parameter], [chain, draw, parameter] or a native result.
    Supply bins for weighted SMC particles. No resampling is performed.
    """
    draws, weights = _posterior_draws(samples)
    if not isinstance(parameters, (tuple, list)) or len(parameters) != 2:
        raise ValueError("Expected two parameter indices.")
    i, j = parameters
    x, y = _parameter(draws, i), _parameter(draws, j)
    if i == j:
        raise ValueError("Expected distinct parameters.")
    labels = ("Joint posterior", f"Parameter {i}", f"Parameter {j}")
    if bins is None:
        if weights is not None:
            raise ValueError("Specify bins to display weighted particles.")
        series = tuple(
            PlotSeries(
                f"Chain {k}" if len(x) > 1 else "Draws", _vector(a), _vector(b), kind="scatter"
            )
            for k, (a, b) in enumerate(zip(x, y, strict=True))
        )
        return PlotData(series, *labels)
    if type(bins) is not int or bins < 2:
        raise ValueError("Expected at least two bins per axis.")
    points = torch.stack((x.flatten(), y.flatten()), dim=-1).detach().cpu().double()
    mass, edges = torch.histogramdd(points, bins=[bins, bins], weight=weights)
    centers = [_vector(e[:-1] + e.diff() / 2) for e in edges]
    return FieldPlotData(*centers, (mass.T / mass.sum()).tolist(), *labels, "Probability mass")


def plot_parameter_pair(samples=None, *, data=None, **kwargs):
    """Render a joint scatter or a binned mass field on native axes."""
    options = {k: kwargs.pop(k) for k in ("parameters", "bins") if k in kwargs}
    if data is None:
        if samples is None:
            raise ValueError("Provide samples or prepared data.")
        data = prepare_parameter_pair_data(samples, **options)
    elif samples is not None or options:
        raise ValueError("Prepared data cannot be combined with sample inputs.")
    return (
        render_field(data, **kwargs)
        if isinstance(data, FieldPlotData)
        else render_plot(data, **kwargs)
    )


def prepare_posterior_predictive_data(
    replicates: Tensor, observed: Tensor, *, coordinates=None, interval=0.9
):
    """Compare observations with pointwise equal-tail replicated observation intervals.

    Supply equally weighted replicates [draw, m] or [chain, draw, m] including
    measurement noise, and observed [m] with NaN for missing readings.
    A single coordinate uses separate quantile markers.
    """
    if not isinstance(replicates, Tensor):
        raise ValueError("Provide a tensor of equally weighted replicated observations.")
    draws, _ = _posterior_draws(replicates)
    if (
        not isinstance(observed, Tensor)
        or observed.shape != draws.shape[-1:]
        or not observed.is_floating_point()
        or torch.isinf(observed).any()
        or not torch.isfinite(observed).any()
    ):
        raise ValueError(
            "Expected aligned observations with at least one finite value and no infinity."
        )
    if type(interval) not in (float, int) or not 0 < interval < 1:
        raise ValueError("Expected an interval probability between zero and one.")
    axis = _axis(len(observed), coordinates)
    tail = (1 - interval) / 2
    values = draws.flatten(0, 1).detach().cpu().double()
    low, median, high = torch.quantile(values, values.new_tensor([tail, 0.5, 1 - tail]), dim=0)
    valid = torch.isfinite(observed)
    observed_axis = tuple(x for x, keep in zip(axis, valid.tolist(), strict=True) if keep)
    if len(axis) == 1:
        # A single vertex is invisible in a line or a filled band.
        prediction = tuple(
            PlotSeries(name, axis, _vector(q), kind="scatter")
            for name, q in (
                (f"{tail:g} quantile", low),
                ("Predictive median", median),
                (f"{1 - tail:g} quantile", high),
            )
        )
    else:
        prediction = (
            PlotSeries(
                "Predictive median",
                axis,
                _vector(median),
                lower=_vector(low),
                upper=_vector(high),
                interval_label=f"{interval:g} pointwise predictive interval",
            ),
        )
    return PlotData(
        (
            *prediction,
            PlotSeries("Observed", observed_axis, _vector(observed[valid]), kind="scatter"),
        ),
        "Posterior predictive check",
        "Observation coordinate",
        "Value",
    )


def plot_posterior_predictive(replicates=None, observed=None, *, data=None, **kwargs):
    """Render an empirical posterior predictive check without calling the simulator."""
    options = {k: kwargs.pop(k) for k in ("coordinates", "interval") if k in kwargs}
    if data is None:
        data = prepare_posterior_predictive_data(replicates, observed, **options)
    elif replicates is not None or observed is not None or options:
        raise ValueError("Prepared data cannot be combined with predictive inputs.")
    return render_plot(data, **kwargs)


def prepare_smc_ess_data(result):
    """Show pre-resampling ESS at each inverse temperature and mark resampling."""
    beta, ess, flags = result.temperatures, result.effective_sample_size, result.resampled
    if (
        beta.ndim != 1
        or not beta.numel()
        or not beta.is_floating_point()
        or (beta <= 0).any()
        or beta[-1] != 1
        or ess.shape != beta.shape
        or not ess.is_floating_point()
        or (ess <= 0).any()
        or flags.shape != beta.shape
        or flags.dtype != torch.bool
    ):
        raise ValueError(
            "Expected aligned SMC temperatures, effective sample sizes and resampling flags."
        )
    axis = _axis(len(beta), _vector(beta))
    series = [
        PlotSeries(
            "Pre-resampling ESS", axis, _vector(ess), kind="line" if len(axis) > 1 else "scatter"
        )
    ]
    if flags.any():
        series.append(
            PlotSeries("Resampled", _vector(beta[flags]), _vector(ess[flags]), kind="scatter")
        )
    return PlotData(
        tuple(series), "SMC diagnostics", "Inverse temperature", "Effective sample size"
    )


def plot_smc_ess(result=None, *, data=None, **kwargs):
    """Render likelihood-tempering diagnostics from a completed SMC run."""
    if data is None:
        if result is None:
            raise ValueError("Provide an SMC result or prepared data.")
        data = prepare_smc_ess_data(result)
    elif result is not None:
        raise ValueError("Prepared data cannot be combined with an SMC result.")
    return render_plot(data, **kwargs)
