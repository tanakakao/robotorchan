"""Likelihood-free comparisons using simulated observations in physical coordinates."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributions import Distribution

from robotorchan.inverse.posterior import _check_event, _draw_prior
from robotorchan.inverse.problem import InverseEvaluation, InverseProblem, _check_tensor
from robotorchan.physics.calibration import gaussian_calibration_log_likelihood


@dataclass(frozen=True, eq=False)
class RejectionABCResult:
    """Equally weighted accepted parameters and their aligned distances.

    Empty samples indicate zero acceptances. evaluations counts simulated
    rows, excluding draws outside bounds. The rate includes all proposals.
    """

    samples: Tensor
    distances: Tensor
    tolerance: float
    num_proposals: int
    evaluations: int
    seed: int

    @property
    def acceptance_rate(self) -> float:
        return len(self.samples) / self.num_proposals


@dataclass(frozen=True, eq=False)
class SyntheticLikelihoodResult:
    """Gaussian plug-in log density and simulated summary moments at one theta."""

    log_likelihood: Tensor
    mean: Tensor
    covariance: Tensor
    evaluations: int
    seed: int


def _check_run(problem: InverseProblem, seed: int) -> None:
    y = problem.observed
    if y.device.type != "cpu" or y.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected CPU float32 or float64 observations.")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Expected an integer seed in [0, 2**63).")


def _summaries(
    result: InverseEvaluation, summary: Callable[[Tensor], Tensor] | None
) -> tuple[Tensor, Tensor]:
    if summary is None:
        return result.observed, result.predicted
    observed = summary(result.observed)
    simulated = summary(result.predicted)
    _check_tensor("observed summary", observed, result.observed)
    _check_tensor("simulated summaries", simulated, result.observed)
    if (
        observed.ndim != 1
        or not observed.numel()
        or simulated.shape != (len(result.theta), observed.numel())
        or not torch.isfinite(observed).all()
        or not torch.isfinite(simulated).all()
    ):
        raise ValueError("Expected finite matching summaries [s] and [n,s].")
    return observed, simulated


@torch.no_grad()
def sample_rejection_abc(
    problem: InverseProblem,
    prior: Distribution,
    *,
    num_proposals: int,
    tolerance: float,
    seed: int,
    summary: Callable[[Tensor], Tensor] | None = None,
    distance: Callable[[Tensor, Tensor], Tensor] | None = None,
) -> RejectionABCResult:
    """Accept prior proposals within a fixed inclusive distance of observed data.

    Each in-bounds row must independently simulate a complete observation.
    A deterministic summary maps retained [...,m] to [...,s]. A distance maps
    simulated [n,s] and observed [s] to [n], defaulting to Euclidean distance.
    The CPU torch seed covers prior draws and one batched simulation.
    """
    _check_run(problem, seed)
    _check_event("prior", prior, problem.parameter_dim)
    if type(num_proposals) is not int or num_proposals < 1:
        raise ValueError("Expected a positive integer num_proposals.")
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected a finite nonnegative tolerance.")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        points, valid = _draw_prior(problem, prior, num_proposals)
        if valid is not None:
            points = points[valid]
        if len(points):
            observed, simulated = _summaries(problem.evaluate(points), summary)
            distances = (
                torch.linalg.vector_norm(simulated - observed, dim=-1)
                if distance is None
                else distance(simulated, observed)
            )
            _check_tensor("distances", distances, observed)
            if (
                distances.shape != (len(points),)
                or not torch.isfinite(distances).all()
                or (distances < 0).any()
            ):
                raise ValueError("Expected one finite nonnegative distance per simulation.")
        else:
            distances = points.new_empty(0)
    accepted = distances <= tolerance
    return RejectionABCResult(
        points[accepted], distances[accepted], tolerance, num_proposals, len(points), seed
    )


@torch.no_grad()
def gaussian_synthetic_log_likelihood(
    problem: InverseProblem,
    theta: Tensor,
    *,
    num_replicates: int,
    seed: int,
    summary: Callable[[Tensor], Tensor] | None = None,
) -> SyntheticLikelihoodResult:
    """Fit a Gaussian to independent replicate summaries at one physical parameter.

    Estimates a summary density using the sample mean and unbiased covariance.
    The plug-in score is random across seeds and is not an unbiased likelihood
    estimator for pseudo-marginal sampling. No extra observation noise is added.
    """
    _check_run(problem, seed)
    if type(num_replicates) is not int or num_replicates < 2:
        raise ValueError("Expected at least two replicates.")
    problem._validate_theta(theta)
    if theta.ndim != 1:
        raise ValueError("Expected one physical parameter vector.")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        result = problem.evaluate(theta.expand(num_replicates, -1))
        observed, simulated = _summaries(result, summary)
    if num_replicates <= len(observed):
        raise ValueError("Replicates must outnumber summary coordinates.")
    if (simulated.amax(0) == simulated.amin(0)).any():
        raise ValueError("Constant summaries cannot give positive definite covariance.")
    mean = simulated.mean(0)
    covariance = torch.cov(simulated.mT).reshape(len(observed), len(observed))
    if not torch.isfinite(mean).all() or not torch.isfinite(covariance).all():
        raise ValueError("Expected finite summary moments.")
    if torch.linalg.matrix_rank(covariance, hermitian=True) < len(observed):
        raise ValueError("Summary covariance must be positive definite.")
    score = gaussian_calibration_log_likelihood(observed, mean, covariance)
    if not torch.isfinite(score):
        raise ValueError("Expected a finite synthetic log likelihood.")
    return SyntheticLikelihoodResult(score, mean, covariance, num_replicates, seed)
