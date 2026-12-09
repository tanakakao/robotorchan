"""Physical components and standard GP composition."""

import pytest
import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from gpytorch.module import Module
from gpytorch.priors import GammaPrior

from robotorchan.models import SingleTaskGP, SingleTaskVariationalGP
from robotorchan.physics import (
    AffinePhysicsCoordinates,
    DimensionlessFeatures,
    PhysicalParameter,
    PhysicsMean,
    SimulatorAdapter,
)


class LinearLaw(Module):
    def __init__(self):
        super().__init__()
        self.slope = PhysicalParameter(
            2.0, trainable=True, lower=0.0, prior=GammaPrior(2.0, 1.0)
        )

    def forward(self, x):
        return self.slope() * x[..., 0] + 3.0


def test_physical_parameter_bounds_prior_and_serialization():
    p = PhysicalParameter(torch.tensor(2.0, dtype=torch.double), trainable=True, lower=0.0)
    assert p.value.item() == pytest.approx(2.0)
    p.set_value(4.0)
    assert p.value.item() == pytest.approx(4.0)
    p.value.backward()
    assert p.raw_value.grad is not None
    with pytest.raises(ValueError):
        p.set_value(0.0)
    clone = PhysicalParameter(torch.tensor(1.0, dtype=torch.double), trainable=True, lower=0.0)
    clone.load_state_dict(p.state_dict())
    torch.testing.assert_close(clone.value, p.value)
    fixed = PhysicalParameter(5.0)
    assert not list(fixed.parameters())
    assert fixed.value.item() == 5.0
    law = LinearLaw()
    assert list(law.named_priors())


@pytest.mark.parametrize("lower,upper", [(0.0, 4.0), (None, 4.0), (None, None)])
def test_parameter_interval_and_upper_bound(lower, upper):
    p = PhysicalParameter(2.0, trainable=True, lower=lower, upper=upper)
    assert p.value.item() == pytest.approx(2.0)
    p.set_value(3.0)
    assert p.value.item() == pytest.approx(3.0)


def test_coordinate_mean_batch_and_gradient():
    x = torch.tensor([[[0.2], [0.8]]], dtype=torch.double, requires_grad=True)
    coordinates = AffinePhysicsCoordinates(
        input_offset=10.0, input_scale=20.0, output_offset=3.0, output_scale=2.0
    )
    mean = PhysicsMean(LinearLaw(), coordinates=coordinates).double()
    y = mean(x)
    torch.testing.assert_close(y, 10.0 + 20.0 * x[..., 0])
    grad = torch.autograd.grad(y.sum(), x)[0]
    torch.testing.assert_close(grad, torch.full_like(x, 20.0))
    with pytest.raises(ValueError):
        AffinePhysicsCoordinates(input_scale=0.0)
    with pytest.raises(ValueError):
        PhysicsMean(lambda x: x)(x)


def test_exact_gp_physical_coordinates_and_acquisition():
    x = torch.linspace(10.0, 30.0, 6, dtype=torch.double).unsqueeze(-1)
    y = 2.0 * x + 3.0
    coordinates = AffinePhysicsCoordinates(
        input_offset=x.min(),
        input_scale=x.max() - x.min(),
        output_offset=y.mean(),
        output_scale=y.std(),
    )
    mean = PhysicsMean(lambda u: 2.0 * u[..., 0] + 3.0, coordinates=coordinates)
    model = SingleTaskGP(
        x,
        y,
        train_Yvar=torch.full_like(y, 0.01),
        mean_module=mean,
        input_transform=Normalize(d=1, bounds=torch.stack([x.min(0).values, x.max(0).values])),
        outcome_transform=Standardize(m=1),
    )
    model.eval()
    query = torch.tensor([[[15.0]], [[25.0]]], dtype=torch.double, requires_grad=True)
    posterior = model.posterior(query)
    torch.testing.assert_close(posterior.mean, 2.0 * query + 3.0)
    assert torch.isfinite(posterior.variance).all()
    acq = qLogExpectedImprovement(model=model, best_f=y.max())
    value = acq(query)
    assert torch.isfinite(torch.autograd.grad(value.sum(), query)[0]).all()


def test_existing_gp_fit_with_physical_parameter():
    x = torch.linspace(0.0, 1.0, 6, dtype=torch.double).unsqueeze(-1)
    y = 2.0 * x + 3.0
    model = SingleTaskGP(
        x, y, mean_module=PhysicsMean(LinearLaw()).double(), outcome_transform=None
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 3}})
    assert torch.isfinite(model.posterior(x).mean).all()
    assert model.mean_module.physical_model.slope.value > 0


def test_variational_gp_identity_coordinates():
    x = torch.linspace(0.0, 1.0, 6, dtype=torch.double).unsqueeze(-1)
    y = 2.0 * x + 3.0
    model = SingleTaskVariationalGP(
        x, y, mean_module=PhysicsMean(LinearLaw()).double(), inducing_points=3
    )
    model.fit(epochs=2)
    assert torch.isfinite(model.posterior(x).mean).all()


def test_dimensionless_features_and_external_simulator():
    features = DimensionlessFeatures(
        torch.tensor([2.0, 4.0]), torch.tensor([[1.0, -1.0], [2.0, 0.0]])
    )
    x = torch.tensor([[4.0, 8.0]], dtype=torch.double, requires_grad=True)
    result = features(x)
    torch.testing.assert_close(result, torch.tensor([[1.0, 4.0]], dtype=torch.double))
    assert torch.isfinite(torch.autograd.grad(result.sum(), x)[0]).all()
    simulator = SimulatorAdapter(lambda u: u.sum())
    with pytest.raises(ValueError):
        simulator.evaluate(x)
    torch.testing.assert_close(
        simulator.evaluate(x.detach()), torch.tensor([[12.0]], dtype=torch.double)
    )
