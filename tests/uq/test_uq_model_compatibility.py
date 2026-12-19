"""Cross-model UQ checks using existing public model and posterior APIs."""

import pytest
import torch
from botorch.models import SingleTaskGP
from botorch.models.gp_regression_fidelity import SingleTaskMultiFidelityGP
from botorch.models.gp_regression_mixed import MixedSingleTaskGP
from torch.distributions import Uniform

from robotorchan.models.temporal import (
    StateSpaceMaternGP,
    make_temporal_local_gp,
    make_temporal_svgp,
)
from robotorchan.physics.means import PhysicsMean
from robotorchan.sensitivity import posterior_sobol_indices, sobol_indices
from robotorchan.uq import assemble_inputs, propagate_uncertainty, threshold_probability


@pytest.mark.parametrize("kind", ["local", "variational", "physics", "mixed", "fidelity"])
def test_cross_model_moments_and_predictive_risk(kind):
    t = torch.linspace(0, 1, 16, dtype=torch.double).unsqueeze(-1)
    y = t.sin() + t.square()
    if kind == "local":
        model = make_temporal_local_gp(t, y, center=0.5, size=10, cutoff=0.8)
    elif kind == "variational":
        model = make_temporal_svgp(t, y, num_inducing=6)
    elif kind == "physics":
        model = SingleTaskGP(t, y, mean_module=PhysicsMean(lambda x: x[..., 0].square()))
    else:
        train = torch.cat((t, (torch.arange(len(t)) % 2).to(t).unsqueeze(-1)), dim=-1)
        y = y + 0.2 * train[:, 1:]
        if kind == "mixed":
            model = MixedSingleTaskGP(train, y, cat_dims=[1])
        else:
            model = SingleTaskMultiFidelityGP(train, y, data_fidelities=[1])
    model.eval()
    law = Uniform(t.new_tensor(0.2), t.new_tensor(0.8))
    samples = torch.linspace(0.2, 0.8, 16, dtype=t.dtype).unsqueeze(-1)
    structured = kind in ("mixed", "fidelity")
    if structured:
        samples = assemble_inputs(samples, fixed={1: 1}, variable_dims=[0])
    result = propagate_uncertainty(model, samples, include_model_uncertainty=True, batch_size=8)
    with torch.no_grad():
        posterior = model.posterior(samples)
        mean = posterior.mean.flatten()
        variance = posterior.variance.flatten()
    torch.testing.assert_close(result.mean, mean.mean())
    torch.testing.assert_close(result.input_variance, mean.var(unbiased=False))
    torch.testing.assert_close(result.conditional_variance, variance.mean())
    torch.testing.assert_close(result.variance, result.input_variance + result.conditional_variance)
    if not structured:
        risk = threshold_probability(model, law, 0.5, 128, predictive=True, seed=9)
        assert 0 <= risk.probability <= 1
    else:
        assert (result.inputs[:, 1] == 1).all()


def test_physics_mean_joint_sensitivity():
    x = torch.quasirandom.SobolEngine(2, scramble=True, seed=12).draw(16, dtype=torch.double)
    y = (x[:, 0] + x[:, 1].square()).unsqueeze(-1)
    model = SingleTaskGP(
        x, y, mean_module=PhysicsMean(lambda z: z[..., 0] + z[..., 1].square())
    ).eval()
    law = [Uniform(x.new_tensor(0.0), x.new_tensor(1.0)) for _ in range(2)]
    point = sobol_indices(model, law, 128, seed=7)
    posterior = posterior_sobol_indices(model, law, 32, n_paths=32, n_replicates=2, seed=7)
    assert point.first_order.shape == (2,)
    assert posterior.first_order_samples.shape == (32, 2)
    assert torch.isfinite(posterior.total_order_interval).all()


def test_state_space_future_marginal_and_joint_uncertainty():
    t = torch.linspace(0, 1, 12, dtype=torch.double).unsqueeze(-1)
    model = StateSpaceMaternGP(t, t.sin(), noise_variance=0.02).eval()
    model.requires_grad_(False)
    model.prepare_future_prediction()
    future = torch.linspace(1.1, 1.5, 8, dtype=t.dtype).unsqueeze(-1)
    latent = propagate_uncertainty(model, future, include_model_uncertainty=True)
    noisy = propagate_uncertainty(
        model, future, include_model_uncertainty=True, observation_noise=True
    )
    with torch.no_grad():
        posterior = model.posterior(future)
        covariance = posterior.distribution.covariance_matrix
        weights = future.new_full((len(future),), 1 / len(future))
        trajectory_variance = weights @ covariance @ weights
    torch.testing.assert_close(latent.mean, posterior.mean.mean())
    torch.testing.assert_close(latent.conditional_variance, posterior.variance.mean())
    torch.testing.assert_close(noisy.variance - latent.variance, t.new_tensor(0.02))
    # Random-time marginal variance is not the variance of the trajectory average.
    assert trajectory_variance > 0
    assert trajectory_variance < latent.conditional_variance
    law = Uniform(t.new_tensor(1.1), t.new_tensor(1.5))
    risk = threshold_probability(model, law, 0.8, 32, predictive=True, seed=5)
    assert 0 <= risk.probability <= 1
