"""Constrained physical calibration and structural discrepancy."""

import pytest
import torch
from gpytorch.kernels import RBFKernel
from gpytorch.priors import GammaPrior, NormalPrior
from torch.distributions import Gamma, MultivariateNormal, Normal
from torch.nn.functional import logsigmoid, softplus

from robotorchan.inverse import make_physical_calibration
from robotorchan.physics import (
    GaussianCalibration,
    ModulatedResidualKernel,
    PhysicalParameter,
    SimulatorAdapter,
    calibration_identifiability,
    sample_calibration_mcmc,
)


def parameter(**kwargs):
    return PhysicalParameter(
        torch.tensor(1.0, dtype=torch.double),
        trainable=True,
        prior=kwargs.pop("prior", NormalPrior(1.0, 0.5)),
        **kwargs,
    ).double()


def setup_target(**kwargs):
    x = torch.tensor([[-1.0], [-0.5], [0.5], [1.0]], dtype=torch.double)
    options = dict(
        inputs=x,
        observed=1.2 * x[:, 0],
        parameters=[parameter(lower=0, upper=2)],
        physical_model=lambda x, t: x[:, 0] * t[0],
        discrepancy_covariance=lambda x, z, t: 0.25 * x @ z.T,
        noise_variance=0.01,
    )
    return make_physical_calibration(**(options | kwargs))


def test_joint_physical_and_discrepancy_gradients_without_state_changes():
    slope = parameter(lower=0, upper=2)
    scale = parameter(lower=0, prior=GammaPrior(2.0, 1.0))
    offset = parameter(upper=2)
    params = [slope, scale, offset]
    original = torch.stack([p.raw_value.detach() for p in params])
    kernel = ModulatedResidualKernel(RBFKernel(), lambda x: x[:, 0]).double()
    noise = original.new_tensor([0.01, 0.03, 0.02, 0.05])
    target = setup_target(
        parameters=params,
        physical_model=lambda x, t: t[0] * x[:, 0] + t[2],
        discrepancy_covariance=lambda x, z, t: t[1].square() * kernel(x, z).to_dense(),
        noise_variance=noise,
    )
    assert type(target) is GaussianCalibration
    r = original.new_tensor([0.35, -0.8, -0.5], requires_grad=True)
    a, b, c = r.unbind()
    k, s, h = 2 * a.sigmoid(), softplus(b), 2 - softplus(-c)
    normal = Normal(r.new_tensor(1.0), 0.5)
    gamma = Gamma(r.new_tensor(2.0), 1.0)
    prior = normal.log_prob(k) + gamma.log_prob(s) + normal.log_prob(h)
    jacobian = (
        r.new_tensor(2.0).log() + logsigmoid(a) + logsigmoid(-a) + logsigmoid(b) + logsigmoid(-c)
    )
    x = target.inputs
    d = s.square() * (x @ x.T) * kernel.base_kernel(x, x).to_dense()
    expected = MultivariateNormal(k * x[:, 0] + h, d + noise.diag()).log_prob(target.observed)
    torch.testing.assert_close(target.log_likelihood(r), expected)
    actual = target(r)
    reference = expected + prior + jacobian
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual, r)[0], torch.autograd.grad(reference, r)[0]
    )
    torch.testing.assert_close(torch.stack([p.raw_value for p in params]), original)
    assert all(p.raw_value.grad is None for p in params)


def test_confounded_trend_loses_information_and_conditions_prediction():
    target = setup_target()
    x = target.inputs
    r = x.new_zeros(1)
    noise = target.noise_variance.diag()
    total = noise + 0.25 * x @ x.T

    def information(cov):
        return calibration_identifiability(
            lambda k: x[:, 0] * k, r, covariance=cov
        ).singular_values.square()

    # Equal trace for the aligned slope and orthogonal offset discrepancies.
    orthogonal = noise + 0.25 * x.square().mean()
    torch.testing.assert_close(information(orthogonal), information(noise))
    torch.testing.assert_close(information(total), 1 / (0.25 + 1 / information(noise)))
    assert information(total) < 0.02 * information(noise)
    prediction = target.conditional_prediction(x.new_tensor([[0.8]]), r)
    slope_variance = 1 / (4 + x.square().sum() / 0.01)
    slope_mean = slope_variance * (x[:, 0] @ (target.observed - x[:, 0])) / 0.01
    torch.testing.assert_close(prediction.mean, (0.8 * (1 + slope_mean))[None])
    torch.testing.assert_close(prediction.variance, (0.8**2 * slope_variance)[None])


def test_external_simulator_receives_physical_rows_and_rejects_autograd():
    rows = []

    def simulate(row):
        rows.append(row)
        return row[0] * row[1]

    target = setup_target(physical_model=SimulatorAdapter(simulate))
    r = target.inputs.new_tensor([0.4])
    torch.testing.assert_close(target(r), setup_target()(r))
    expected = torch.cat([target.inputs, (2 * r.sigmoid()).expand(4, 1)], dim=-1)
    torch.testing.assert_close(torch.stack(rows), expected)
    with pytest.raises(ValueError, match="autograd"):
        target(r.requires_grad_())
    result = sample_calibration_mcmc(
        target, r.detach(), num_samples=5, warmup=2, generator=torch.Generator().manual_seed(0)
    )
    assert result.samples.shape == (1, 5, 1)
    assert len(rows) == 4 * (1 + 1 + 2 + 5)
    assert all(0 < row[1] < 2 for row in rows)


def test_prior_exclusion_and_saturation_before_simulation():
    def fail(x, t):
        pytest.fail("Excluded coordinates must not reach the simulator")

    p = parameter(prior=GammaPrior(2.0, 1.0))
    target = setup_target(parameters=[p], physical_model=fail)
    assert torch.isneginf(target(target.inputs.new_tensor([-0.3])))
    with pytest.raises(ValueError, match="saturated"):
        setup_target(physical_model=fail)(target.inputs.new_tensor([1000.0]))


@pytest.mark.parametrize(
    "params",
    [
        [],
        [PhysicalParameter(torch.tensor(1.0, dtype=torch.double))],
        [parameter(prior=NormalPrior(torch.ones(2), torch.ones(2)))],
    ],
)
def test_independent_scalar_priors_required(params):
    with pytest.raises(ValueError, match=r"prior|PhysicalParameter"):
        setup_target(parameters=params)


def test_invalid_coordinates_and_failed_callbacks():
    target = setup_target()
    x = target.inputs
    for bad in (x.new_zeros(2), x.new_tensor([torch.nan]), x.new_zeros(1, 1)):
        with pytest.raises(ValueError, match="raw coordinate"):
            target(bad)
    with pytest.raises(ValueError, match="dtype"):
        target(x.new_zeros(1).float())
    with pytest.raises(ValueError, match="dtype"):
        setup_target(noise_variance=torch.ones(4, dtype=torch.float))
    r = x.new_zeros(1)
    with pytest.raises(ValueError, match="finite physical mean"):
        setup_target(physical_model=lambda x, t: x[:, 0] * torch.nan)(r)

    # Measurement noise would hide this invalid discrepancy in the sum.
    def bad_kernel(x, z, t):
        return -0.001 * torch.eye(len(x), dtype=x.dtype)

    with pytest.raises(ValueError, match="positive semidefinite"):
        setup_target(discrepancy_covariance=bad_kernel)(r)

    def wrong_cross(x, z, t):
        return x @ z.T if x is z else z @ x.T

    with pytest.raises(ValueError, match="cross covariance"):
        setup_target(discrepancy_covariance=wrong_cross).conditional_prediction(x[:1], r)
