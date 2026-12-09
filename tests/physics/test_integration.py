"""Coordinate construction and existing GP integration contracts."""

import pytest
import torch
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.models import (
    MixedSingleTaskGP,
    MixedSingleTaskVariationalGP,
    SingleTaskGP,
    SingleTaskVariationalGP,
)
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


def test_native_mixed_exact_physical_mean():
    x = torch.tensor([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]], dtype=torch.double)
    y = (2.0 * x[:, 0] + x[:, 1]).unsqueeze(-1)
    model = MixedSingleTaskGP(
        x,
        y,
        cat_dims=[1],
        mean_module=PhysicsMean(lambda u: 2.0 * u[..., 0] + u[..., 1]),
        outcome_transform=None,
    )
    model.eval()
    torch.testing.assert_close(model.posterior(x).mean, y)
    assert model.cat_dims == (1,)


def test_variational_fit_uses_matched_coordinates():
    x = torch.linspace(10.0, 30.0, 8, dtype=torch.double).unsqueeze(-1)
    y = 2.0 * x + 3.0
    coords, it, ot = make_physics_transforms(x, y)
    model = SingleTaskVariationalGP(
        x,
        y,
        mean_module=PhysicsMean(lambda u: 2.0 * u[..., 0] + 3.0, coordinates=coords),
        input_transform=it,
        outcome_transform=ot,
        inducing_points=4,
    )
    model_x, model_y = model._variational_training_data()
    torch.testing.assert_close(model_x, (x - x.min()) / (x.max() - x.min()))
    torch.testing.assert_close(model_y, (y - y.mean()) / y.std())
    torch.testing.assert_close(model.model.mean_module(model_x), model_y.squeeze(-1))
    means = ot.means.clone()
    stdvs = ot.stdvs.clone()
    model.fit(epochs=2, batch_size=4)
    torch.testing.assert_close(ot.means, means)
    torch.testing.assert_close(ot.stdvs, stdvs)
    torch.testing.assert_close(model.raw_train_X, x)
    torch.testing.assert_close(model.raw_train_Y, y)
    assert torch.isfinite(model.posterior(x).mean).all()
