"""Check acquisition visualization against native BoTorch batch semantics."""

from __future__ import annotations

import pytest
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.acquisition.monte_carlo import qExpectedImprovement
from botorch.models import SingleTaskGP
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.visualization import (
    plot_acquisition,
    plot_acquisition_surface,
    plot_candidates,
    prepare_acquisition_batches_data,
    prepare_acquisition_data,
    prepare_acquisition_surface_data,
    prepare_candidate_data,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_analytic_acquisition(dtype):
    X = torch.linspace(0.0, 1.0, 8, dtype=dtype).unsqueeze(-1)
    Y = (X * 4).sin()
    model = SingleTaskGP(X, Y).eval()
    acq = LogExpectedImprovement(model, best_f=Y.max())
    data = prepare_acquisition_data(acq, X.flip(0), candidates=X[2:4], observations=X[:2])
    with torch.no_grad():
        expected = acq(X.unsqueeze(-2))
    torch.testing.assert_close(torch.tensor(data.series[0].y, dtype=dtype), expected)
    assert data.series[1].name == "Observations"
    assert data.series[2].name == "Candidates"
    torch.testing.assert_close(
        torch.tensor(data.series[2].y, dtype=dtype), expected[2:4]
    )
    assert not model.training


def test_joint_acquisition_and_pending_points():
    X = torch.linspace(0.0, 1.0, 8, dtype=torch.double).unsqueeze(-1)
    Y = X.sin()
    model = SingleTaskGP(X, Y).eval()
    acq = qExpectedImprovement(
        model,
        best_f=Y.max(),
        sampler=SobolQMCNormalSampler(torch.Size([32]), seed=3),
        X_pending=X[:1],
    )
    companions = X[1:2]
    batches = torch.cat((X.unsqueeze(-2), companions.expand(len(X), 1, 1)), dim=1)
    pending = acq.X_pending.clone()
    data = prepare_acquisition_data(acq, X, companions=companions)
    joint = prepare_acquisition_batches_data(acq, batches)
    with torch.no_grad():
        expected = acq(batches)
    torch.testing.assert_close(torch.tensor(data.series[0].y, dtype=X.dtype), expected)
    torch.testing.assert_close(torch.tensor(joint.series[0].y, dtype=X.dtype), expected)
    torch.testing.assert_close(acq.X_pending, pending)
    assert "q=2" in data.title


def test_field_and_fixed_slice():
    bounds = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    fixed = torch.tensor([0.0, 0.0, 0.25])

    def acquisition(batches):
        return batches.sum(dim=(-2, -1))

    data = prepare_acquisition_surface_data(
        acquisition, bounds, fixed_values=fixed, resolution=3, chunk_size=2
    )
    assert data.z == ((0.25, 0.75, 1.25), (0.75, 1.25, 1.75), (1.25, 1.75, 2.25))
    assert "x2=0.25" in data.title
    with pytest.raises(ValueError, match="fixed_values"):
        prepare_acquisition_surface_data(acquisition, bounds)
    points = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="fixed"):
        prepare_acquisition_data(acquisition, points)


def test_validation_and_gradient_mode():
    X = torch.linspace(0, 1, 4).unsqueeze(-1)

    def acquisition(batches):
        assert torch.is_grad_enabled()
        return batches.sum(dim=(-2, -1))

    data = prepare_acquisition_data(acquisition, X, enable_grad=True)
    assert data.series[0].y == pytest.approx(tuple(X[:, 0].tolist()))
    with pytest.raises(ValueError, match="one scalar"):
        prepare_acquisition_data(lambda batches: batches[:, 0], X)
    with pytest.raises(ValueError, match="chunk_size"):
        prepare_acquisition_data(acquisition, X, chunk_size=0)


def test_candidate_projection():
    candidates = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    data = prepare_candidate_data(
        candidates, observations=candidates[:1], pending=candidates[1:], dimensions=(2, 0)
    )
    assert [item.name for item in data.series] == ["Observations", "Pending", "Candidates"]
    assert data.series[-1].x == (3.0, 6.0)
    assert data.series[-1].y == (1.0, 4.0)


def test_native_renderers():
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly.graph_objects")
    import matplotlib.pyplot as plt

    def acquisition(batches):
        return batches.sum(dim=(-2, -1))

    X = torch.linspace(0.0, 1.0, 5).unsqueeze(-1)
    data = prepare_acquisition_data(acquisition, X)
    ax = plot_acquisition(data=data, series_kwargs={"Acquisition": {"color": "navy"}})
    try:
        assert ax.lines[0].get_color() == "navy"
    finally:
        plt.close(ax.figure)
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    fig = plot_acquisition_surface(acquisition, bounds, resolution=3, backend="plotly")
    assert fig.data[0].type == "heatmap"
    fig = plot_candidates(bounds, backend="plotly")
    assert fig.data[0].mode == "markers"
