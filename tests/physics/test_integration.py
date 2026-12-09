"""Coordinate construction and existing GP integration contracts."""

import pytest
import torch
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.models import MixedSingleTaskVariationalGP, SingleTaskGP
from robotorchan.models.base import make_mixed_covar_module
from robotorchan.physics import PhysicsMean, make_physics_transforms


def test_matched_transforms_and_exact_conditioning():
    x = torch.linspace(10.0, 30.0, 6, dtype=torch.double).unsqueeze(-1)
    y = 2.0 * x + 3.0
    coords, it, ot = make_physics_transforms(x, y)
    model = SingleTaskGP(
        x,
        y,
        mean_module=PhysicsMean(lambda u: 2.0 * u[..., 0] + 3.0, coordinates=coords),
        input_transform=it,
        outcome_transform=ot,
    )
    model.eval()
    query = torch.tensor([[15.0]], dtype=torch.double)
    torch.testing.assert_close(model.posterior(query).mean, 2.0 * query + 3.0)
    conditioned = model.condition_on_observations(query, 2.0 * query + 3.0)
    torch.testing.assert_close(conditioned.posterior(query).mean, 2.0 * query + 3.0)
    fantasy = model.fantasize(query, sampler=SobolQMCNormalSampler(torch.Size([4]), seed=7))
    posterior = fantasy.posterior(query)
    assert posterior.mean.shape == (4, 1, 1)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()


def test_constant_output_standardization_uses_actual_scale():
    x = torch.arange(4, dtype=torch.double).unsqueeze(-1)
    y = torch.full_like(x, 3.0)
    coords, _, ot = make_physics_transforms(x, y)
    torch.testing.assert_close(coords.output_scale, ot.stdvs.squeeze())
    assert coords.output_scale > 0
    with pytest.raises(ValueError):
        make_physics_transforms(torch.ones_like(x), y)


def test_mixed_covariance_and_variational_mean():
    x = torch.tensor([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]], dtype=torch.double)

    def physical_law(u):
        return 2.0 * u[..., 0] + u[..., 1]

    y = physical_law(x).unsqueeze(-1)
    model = SingleTaskGP(
        x,
        y,
        mean_module=PhysicsMean(physical_law),
        covar_module=make_mixed_covar_module(input_dim=2, cat_dims=[1]),
        outcome_transform=None,
    )
    torch.testing.assert_close(model.posterior(x).mean, y)
    variational = MixedSingleTaskVariationalGP(
        x, y, cat_dims=[1], mean_module=PhysicsMean(physical_law), inducing_points=3
    )
    variational.fit(epochs=2)
    assert torch.isfinite(variational.posterior(x).mean).all()
