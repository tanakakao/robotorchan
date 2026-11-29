import pytest
import torch
from botorch.acquisition.monte_carlo import qUpperConfidenceBound

from robotorchan.models.temporal import (
    make_temporal_ski_gp,
    make_temporal_svgp,
    temporal_inducing_indices,
    temporal_local_indices,
)


def test_ski_joint_posterior():
    x = torch.linspace(0, 1, 16, dtype=torch.double).unsqueeze(-1)
    model = make_temporal_ski_gp(x, x.sin(), grid_size=32, grid_bounds=(-0.2, 1.2))
    model.eval()
    query = torch.tensor([[0.4], [0.7]], dtype=x.dtype, requires_grad=True)
    posterior = model.posterior(query)
    assert posterior.mean.shape == (2, 1)
    assert torch.isfinite(posterior.variance).all()
    assert posterior.rsample(torch.Size([3])).shape == (3, 2, 1)
    posterior.mean.sum().backward()
    assert torch.isfinite(query.grad).all()


def test_local_cutoff():
    x = torch.tensor([[4.0], [1.0], [3.0], [2.0]])
    assert temporal_local_indices(x, center=4, size=2, cutoff=3).tolist() == [2, 3]
    with pytest.raises(ValueError):
        temporal_local_indices(x, center=4, size=2, cutoff=0)


def test_temporal_inducing_rows():
    x = torch.tensor([[4.0, 0.0], [1.0, 1.0], [3.0, 0.0], [2.0, 1.0]])
    assert temporal_inducing_indices(x, num_inducing=2).tolist() == [1, 0]
    with pytest.raises(ValueError):
        temporal_inducing_indices(x, num_inducing=5)


def test_temporal_svgp_minibatch_and_acquisition():
    torch.manual_seed(42)
    x = torch.linspace(0, 1, 24, dtype=torch.double).unsqueeze(-1)
    model = make_temporal_svgp(x, x.sin(), num_inducing=6)
    model.fit(epochs=3, batch_size=8)
    query = torch.tensor([[[0.4], [0.7]]], dtype=x.dtype, requires_grad=True)
    posterior = model.posterior(query)
    assert posterior.mean.shape == (1, 2, 1)
    assert torch.isfinite(posterior.variance).all()
    acquisition = qUpperConfidenceBound(model, beta=0.2)
    value = acquisition(query)
    assert torch.isfinite(value).all()
    value.sum().backward()
    assert torch.isfinite(query.grad).all()
