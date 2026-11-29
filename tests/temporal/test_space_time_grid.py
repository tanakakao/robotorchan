"""Cartesian grid conversion and missing-observation native Kronecker inference."""

import pytest
import torch
from gpytorch.kernels import MaternKernel, ScaleKernel

from robotorchan.models.structured.latent_kronecker import LatentKroneckerGP
from robotorchan.temporal import make_temporal_kernel, space_time_grid


def test_grid_provenance_and_missing():
    s = torch.tensor([[1.0], [0.0], [1.0], [0.0]], dtype=torch.double)
    t = s.new_tensor([0.5, 0.0, 1.0, 1.0])
    y = s.new_tensor([2.0, 1.0, 3.0, 4.0])
    grid = space_time_grid(s, t, y)
    assert grid.Y.shape == (2, 3)
    torch.testing.assert_close(grid.Y[grid.spatial_rows, grid.time_rows], y)
    assert torch.isnan(grid.Y).sum() == 2
    with pytest.raises(ValueError, match="duplicate"):
        space_time_grid(s[[0, 0]], t[[0, 0]], y[[0, 0]])


def test_missing_grid_latent_kronecker_fit_and_joint_paths():
    torch.manual_seed(83)
    space = torch.linspace(0.1, 0.9, 4, dtype=torch.double)[:, None]
    times = space.new_tensor([0.0, 0.25, 0.7, 1.0])
    s = space.repeat_interleave(len(times), dim=0)
    t = times.repeat(len(space))
    y = 5 + torch.sin(3 * s[:, 0] + 2 * t)
    keep = torch.ones(len(y), dtype=torch.bool)
    keep[[1, 6, 12]] = False
    grid = space_time_grid(s[keep], t[keep], y[keep])
    model = LatentKroneckerGP(
        train_X=grid.X,
        train_T=grid.T,
        train_Y=grid.Y,
        covar_module_X=ScaleKernel(MaternKernel(nu=1.5)).double(),
        covar_module_T=make_temporal_kernel("matern").double(),
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    query_s = space.new_tensor([[0.2], [0.8]])
    query_t = space.new_tensor([[0.4], [1.1]])
    with torch.no_grad():
        p = model.posterior(query_s, query_t)
        # Native LatentKronecker moments are flattened, while paths retain
        # the Cartesian (space, time) axes.
        assert p.mean.shape == (4,)
        assert p.variance.shape == p.mean.shape
        assert torch.isfinite(p.mean).all()
        assert torch.isfinite(p.variance).all()
        samples = p.rsample(torch.Size([4]))
        assert samples.shape == (4, 2, 2)
        assert torch.isfinite(samples).all()
