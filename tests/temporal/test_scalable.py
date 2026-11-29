import pytest
import torch

from robotorchan.models.temporal import make_temporal_ski_gp, temporal_local_indices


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
