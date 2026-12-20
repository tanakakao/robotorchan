"""BoTorch-native posterior and kernel visualization preparation."""

from __future__ import annotations

from statistics import NormalDist

import torch
from botorch.posteriors.gpytorch import GPyTorchPosterior
from torch import Tensor

from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._render import render_plot


def _vector(values: Tensor) -> tuple[float, ...]:
    return tuple(values.detach().cpu().tolist())


def _inputs(X: Tensor, dimension: int) -> Tensor:
    if X.ndim != 2 or not X.shape[0] or not X.shape[1]:
        raise ValueError("X must be a nonempty n by d tensor.")
    if not X.is_floating_point() or not torch.isfinite(X).all():
        raise ValueError("X must contain finite floating-point coordinates.")
    if not 0 <= dimension < X.shape[-1]:
        raise ValueError("Invalid input dimension.")
    return X


def _output(values: Tensor, n: int, output_index: int | None) -> Tensor:
    if values.ndim != 2 or values.shape[0] != n:
        raise ValueError("Expected an unbatched posterior with shape n by m.")
    if output_index is None:
        if values.shape[1] != 1:
            raise ValueError("Specify output_index for multi-output predictions.")
        output_index = 0
    if not 0 <= output_index < values.shape[1]:
        raise ValueError("Invalid output_index.")
    return values[:, output_index]


def _posterior(model, X, observation_noise):
    if getattr(model, "training", False):
        raise ValueError("Call model.eval() before visualization.")
    return model.posterior(X, observation_noise=observation_noise)


def _ordered(X, dimension):
    X = _inputs(X, dimension)
    order = X[:, dimension].argsort()
    X = X[order]
    if (X[1:, dimension] <= X[:-1, dimension]).any():
        raise ValueError("Plot coordinates must be distinct.")
    other = [i for i in range(X.shape[1]) if i != dimension]
    if other and not torch.equal(X[:, other], X[:1, other].expand_as(X[:, other])):
        raise ValueError("All other input dimensions must be fixed for a slice.")
    return X


@torch.no_grad()
def prepare_posterior_data(
    model,
    X: Tensor,
    *,
    train_X: Tensor | None = None,
    train_Y: Tensor | None = None,
    dimension: int = 0,
    output_index: int | None = None,
    observation_noise: bool = False,
    interval: float | None = 0.95,
    interval_method: str = "gaussian",
    num_samples: int = 1024,
) -> PlotData:
    """Prepare a 1D posterior slice without fitting or moving the model.

    Gaussian intervals require a GPyTorchPosterior. For other posteriors
    supporting rsample, use interval_method="sample". Intervals are marginal,
    not simultaneous. Training observations are included only on the slice.
    """
    X = _ordered(X, dimension)
    if interval is not None and not 0 < interval < 1:
        raise ValueError("interval must be between zero and one.")
    if interval_method not in ("gaussian", "sample"):
        raise ValueError("Unknown interval_method.")
    posterior = _posterior(model, X, observation_noise)
    mean = _output(posterior.mean, len(X), output_index)
    lower = upper = label = None
    if interval is not None:
        if interval_method == "gaussian":
            if not isinstance(posterior, GPyTorchPosterior):
                raise ValueError("Gaussian intervals require a GPyTorchPosterior.")
            std = _output(posterior.variance, len(X), output_index).clamp_min(0).sqrt()
            z = NormalDist().inv_cdf((1 + interval) / 2)
            lower, upper = _vector(mean - z * std), _vector(mean + z * std)
        else:
            if num_samples < 2:
                raise ValueError("num_samples must be at least two.")
            samples = posterior.rsample(torch.Size([num_samples]))
            if samples.ndim != 3 or samples.shape[1:] != posterior.mean.shape:
                raise ValueError("Expected samples of shape s by n by m.")
            index = 0 if output_index is None else output_index
            tail = (1 - interval) / 2
            values = samples[:, :, index]
            lower = _vector(torch.quantile(values, tail, dim=0))
            upper = _vector(torch.quantile(values, 1 - tail, dim=0))
        label = f"{interval:.0%} marginal {interval_method} interval"
    series = [
        PlotSeries("Mean", _vector(X[:, dimension]), _vector(mean), lower=lower,
                   upper=upper, interval_label=label)
    ]
    if (train_X is None) != (train_Y is None):
        raise ValueError("Provide both train_X and train_Y.")
    if train_X is not None:
        _inputs(train_X, dimension)
        if train_X.shape[1] != X.shape[1]:
            raise ValueError("Training inputs must match the prediction dimension.")
        if train_Y.ndim == 1:
            train_Y = train_Y.unsqueeze(-1)
        values = _output(train_Y, len(train_X), output_index)
        other = [i for i in range(X.shape[1]) if i != dimension]
        mask = torch.ones(len(train_X), dtype=torch.bool, device=train_X.device)
        if other:
            mask = torch.isclose(train_X[:, other], X[0, other].to(train_X)).all(dim=-1)
        if mask.any():
            series.append(
                PlotSeries("Observations", _vector(train_X[mask, dimension]),
                           _vector(values[mask.to(values.device)]), kind="scatter")
            )
    target = "Observation" if observation_noise else "Latent"
    return PlotData(tuple(series), f"{target} posterior", f"x{dimension}", "Response")


def plot_posterior(model=None, X=None, *, data=None, mean_kwargs=None,
                   observation_kwargs=None, interval_kwargs=None, **kwargs):
    """Plot a posterior directly or redraw previously prepared data.

    Preparation arguments are explicit in prepare_posterior_data; remaining
    keyword arguments are passed to the common renderer.
    """
    preparation = {}
    for key in ("train_X", "train_Y", "dimension", "output_index",
                "observation_noise", "interval", "interval_method", "num_samples"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if model is None or X is None:
            raise ValueError("Provide model and X, or prepared data.")
        data = prepare_posterior_data(model, X, **preparation)
    elif model is not None or X is not None or preparation:
        raise ValueError("Prepared data cannot be combined with prediction arguments.")
    styles = dict(kwargs.pop("series_kwargs", {}) or {})
    for name, options in (("Mean", mean_kwargs), ("Observations", observation_kwargs)):
        if options is not None:
            styles[name] = {**styles.get(name, {}), **options}
    bands = None if interval_kwargs is None else {"Mean": interval_kwargs}
    return render_plot(data, series_kwargs=styles, interval_kwargs=bands, **kwargs)


@torch.no_grad()
def prepare_posterior_samples_data(
    model,
    X: Tensor,
    *,
    num_samples: int = 10,
    dimension: int = 0,
    output_index: int | None = None,
    observation_noise: bool = False,
) -> PlotData:
    """Draw joint posterior paths across all supplied coordinates."""
    if num_samples < 1:
        raise ValueError("num_samples must be positive.")
    X = _ordered(X, dimension)
    posterior = _posterior(model, X, observation_noise)
    samples = posterior.rsample(torch.Size([num_samples]))
    if samples.ndim != 3 or samples.shape[:2] != (num_samples, len(X)):
        raise ValueError("Expected samples of shape s by n by m.")
    series = tuple(
        PlotSeries(f"Sample {i + 1}", _vector(X[:, dimension]),
                   _vector(_output(sample, len(X), output_index)))
        for i, sample in enumerate(samples)
    )
    target = "Observation" if observation_noise else "Latent"
    return PlotData(series, f"{target} posterior samples", f"x{dimension}", "Response")


def plot_posterior_samples(model=None, X=None, *, data=None, num_samples=10,
                           dimension=0, output_index=None, observation_noise=False, **kwargs):
    """Render joint posterior sample paths."""
    if data is None:
        if model is None or X is None:
            raise ValueError("Provide model and X, or prepared data.")
        data = prepare_posterior_samples_data(
            model, X, num_samples=num_samples, dimension=dimension,
            output_index=output_index, observation_noise=observation_noise,
        )
    elif model is not None or X is not None:
        raise ValueError("Prepared data cannot be combined with model inputs.")
    return render_plot(data, **kwargs)
