"""External simulator and learned physical prior in a joint fidelity GP."""

import torch
from botorch.acquisition.analytic import UpperConfidenceBound
from gpytorch.kernels import RBFKernel

from robotorchan.acquisition.active_learning.epig import qJointExpectedPredictiveInformationGain
from robotorchan.models import SingleTaskGP
from robotorchan.optim.dispatch import optimize_acqf
from robotorchan.physics import (
    ExternalPhysicsEnsemble,
    PhysicalCovarianceKernel,
    PhysicsMean,
    SimulatorAdapter,
    autoregressive_fidelity_kernel,
)


def test_external_solver_multifidelity_joint_conditioning():
    # A mock low-fidelity response, evaluated outside autograd.
    simulator = SimulatorAdapter(lambda row: float(row[0] * (1 - row[0])))
    design = torch.linspace(0.1, 0.9, 7, dtype=torch.double).unsqueeze(-1)
    low_y = simulator.evaluate(design)
    high_x = design[[1, 3, 5]]
    high_y = 1.2 * simulator.evaluate(high_x) + 0.03 * high_x

    def predict(x):
        z = x[..., :1]
        response = z * (1 - z)
        return torch.stack((0.9 * response, response, 1.1 * response), dim=-3)

    external = ExternalPhysicsEnsemble(predict)

    def law(x):
        scale = 1 + 0.2 * x[..., 1]
        return scale * external.physical_mean(x[..., :1])

    physical = PhysicalCovarianceKernel(external.physical_covariance)
    # The physical callback ignores the fidelity feature itself.
    kernel = autoregressive_fidelity_kernel(
        [physical + RBFKernel(active_dims=(0,)), RBFKernel(active_dims=(0,))],
        [1.2],
        fidelity_dim=1,
    )
    train_x = torch.cat(
        (
            torch.cat((design, torch.zeros_like(design)), dim=-1),
            torch.cat((high_x, torch.ones_like(high_x)), dim=-1),
        )
    )
    train_y = torch.cat((low_y, high_y))
    gp = SingleTaskGP(
        train_x,
        train_y,
        train_Yvar=torch.full_like(train_y, 0.001),
        mean_module=PhysicsMean(law),
        covar_module=kernel,
        outcome_transform=None,
    ).eval()
    query = design.new_tensor([[0.4, 0.0], [0.4, 1.0]])
    prior = kernel(query).to_dense()
    posterior = gp.posterior(query)
    assert prior[0, 1] > 0
    assert (posterior.variance.squeeze(-1) < prior.diagonal()).all()
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.mvn.covariance_matrix).all()
    # Compare admissible measurement fidelities for a high-fidelity target.
    target_x = torch.cat((design, torch.ones_like(design)), dim=-1)
    information = qJointExpectedPredictiveInformationGain(
        gp, target_X=target_x, observation_noise=0.001
    )
    candidates = query.unsqueeze(-2)
    scores = information(candidates)
    assert scores.shape == (2,)
    assert (scores >= 0).all()
    assert torch.isfinite(scores).all()

    # Optimize the target response at a fixed, admissible fidelity.
    acquisition = UpperConfidenceBound(gp, beta=0.2)
    candidate, value = optimize_acqf(
        acquisition,
        design.new_tensor([[0.0, 0.0], [1.0, 1.0]]),
        q=1,
        fixed_features={1: 1.0},
        optimizer="sobol",
        raw_samples=16,
        seed=23,
    )
    assert candidate.shape == (1, 2)
    assert candidate[0, 1] == 1.0
    assert torch.isfinite(value).all()
