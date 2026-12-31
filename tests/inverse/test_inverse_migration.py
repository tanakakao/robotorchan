"""Public interoperability when moving a fixed calibration to inverse inference."""

import torch
from torch.distributions import MultivariateNormal

from robotorchan.inverse import (
    GaussianInverseState,
    InversePosterior,
    InverseProblem,
    LinearObservation,
    fit_inverse_map,
)
from robotorchan.physics import GaussianCalibration, calibration_laplace


def test_fixed_discrepancy_matches_calibration_and_exact_conditioning():
    # The original calibration sees only measured rows. The inverse problem
    # carries a missing row and the full noise and discrepancy matrices.
    x = torch.tensor([-0.5, 0.0, 1.0, 1.5], dtype=torch.double)
    design = torch.stack((torch.ones_like(x), x), dim=-1)
    observed = x.new_tensor([0.0, torch.nan, 2.0, 2.3])
    keep = observed.isfinite()
    variance = x.new_tensor([0.2, 0.3, 0.5, 0.4])
    prior = MultivariateNormal(x.new_zeros(2), x.new_tensor([[1.0, 0.2], [0.2, 1.0]]))

    def discrepancy(a, b, theta):
        return 0.15 * torch.exp(-torch.cdist(a, b).square())

    calibration = GaussianCalibration(
        inputs=design[keep],
        observed=observed[keep],
        physical_model=lambda h, theta: h @ theta,
        discrepancy_covariance=discrepancy,
        noise_variance=variance[keep],
        log_prior=prior.log_prob,
    )
    problem = InverseProblem(
        parameter_dim=2, observed=observed, mask=keep, forward=LinearObservation(design)
    )
    residual_covariance = discrepancy(design, design, prior.mean)
    target = InversePosterior(
        problem=problem,
        prior=prior,
        noise=variance.diag(),
        discrepancy_covariance=residual_covariance,
    )
    starts = x.new_tensor([[0.0, 0.0], [0.5, 1.0]])
    expected = torch.stack([calibration.log_likelihood(point) for point in starts])
    torch.testing.assert_close(target.log_likelihood(starts), expected)
    for point in starts:
        torch.testing.assert_close(target(point), calibration(point))
        torch.testing.assert_close(
            torch.autograd.functional.jacobian(target, point),
            torch.autograd.functional.jacobian(calibration, point),
        )

    # Condition the correlated readings jointly, then compare both moments.
    exact = (
        GaussianInverseState(prior)
        .update(
            design[keep],
            observed[keep],
            (variance.diag() + residual_covariance)[keep][:, keep],
            observation_ids=["a", "c", "d"],
        )
        .posterior
    )
    fit = fit_inverse_map(target, starts)
    torch.testing.assert_close(fit.estimate, exact.mean, atol=1e-5, rtol=1e-5)
    laplace = calibration_laplace(target, fit.estimate)
    torch.testing.assert_close(laplace.covariance_matrix, exact.covariance_matrix)
