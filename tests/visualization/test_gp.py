"""Numerical checks for GP visualization data and optional renderers."""

from __future__ import annotations

import pytest
import torch
from botorch.models import SingleTaskGP
from gpytorch.kernels import RBFKernel

from robotorchan.visualization import (
    plot_posterior,
    prepare_covariance_data,
    prepare_kernel_data,
    prepare_posterior_data,
    prepare_posterior_samples_data,
    prepare_prediction_surface_data,
    render_field,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_posterior_moments(dtype):
    X = torch.linspace(0, 1, 8, dtype=dtype).unsqueeze(-1)
    Y = X.sin()
    model = SingleTaskGP(X, Y).eval()
    with torch.no_grad():
        posterior = model.posterior(X)
    data = prepare_posterior_data(model, X.flip(0), train_X=X, train_Y=Y)
    mean = torch.tensor(data.series[0].y, dtype=dtype)
    torch.testing.assert_close(mean, posterior.mean[:, 0])
    lower = torch.tensor(data.series[0].lower, dtype=dtype)
    torch.testing.assert_close(
        lower, posterior.mean[:, 0] - 1.959963984540054 * posterior.variance[:, 0].sqrt()
    )
    assert data.series[1].kind == "scatter"
    assert not model.training
    samples = prepare_posterior_samples_data(model, X, num_samples=3)
    assert len(samples.series) == 3
    cov = prepare_covariance_data(model, X)
    torch.testing.assert_close(
        torch.tensor(cov.z, dtype=dtype), posterior.distribution.covariance_matrix
    )


def test_field_matches_native_predictions():
    X = torch.rand(8, 2, dtype=torch.double)
    model = SingleTaskGP(X, X.sum(-1, keepdim=True)).eval()
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=X.dtype)
    data = prepare_prediction_surface_data(model, bounds, resolution=4)
    xx, yy = torch.meshgrid(
        torch.tensor(data.x, dtype=X.dtype),
        torch.tensor(data.y, dtype=X.dtype),
        indexing="xy",
    )
    points = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
    with torch.no_grad():
        expected = model.posterior(points).mean.reshape(4, 4)
    torch.testing.assert_close(torch.tensor(data.z, dtype=X.dtype), expected)
    with pytest.raises(ValueError, match="fixed"):
        prepare_posterior_data(model, X)


def test_kernel_matches_native():
    X = torch.linspace(0, 1, 5, dtype=torch.double).unsqueeze(-1)
    kernel = RBFKernel().double()
    data = prepare_kernel_data(kernel, X)
    torch.testing.assert_close(
        torch.tensor(data.z, dtype=X.dtype), kernel(X).to_dense()
    )


def test_native_renderers():
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly.graph_objects")
    import matplotlib.pyplot as plt

    X = torch.linspace(0, 1, 5, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(X, X.sin()).eval()
    prepared = prepare_posterior_data(model, X)
    ax = plot_posterior(data=prepared, mean_kwargs={"color": "navy"})
    try:
        assert ax.lines[0].get_color() == "navy"
    finally:
        plt.close(ax.figure)
    data = prepare_kernel_data(RBFKernel().double(), X)
    for kind in ("heatmap", "contour", "surface"):
        ax = render_field(data, kind=kind, field_kwargs={"cmap": "viridis"})
        plt.close(ax.figure)
        fig = render_field(data, kind=kind, backend="plotly")
        assert fig.data[0].type == kind
