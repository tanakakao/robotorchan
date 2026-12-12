"""Finite Gaussian conditioning, constrained draws and variational sign likelihoods."""

import math

import torch
from torch import Tensor


def _validate_gaussian(mean: Tensor, covariance: Tensor) -> None:
    if mean.ndim != 1 or not mean.is_floating_point() or mean.numel() == 0:
        raise ValueError("Expected a nonempty floating joint mean vector.")
    if covariance.shape != (mean.numel(), mean.numel()):
        raise ValueError("Covariance shape must match mean.")
    if covariance.dtype != mean.dtype or covariance.device != mean.device:
        raise ValueError("Covariance must match mean dtype and device.")
    if not torch.isfinite(mean).all() or not torch.isfinite(covariance).all():
        raise ValueError("Gaussian moments must be finite.")
    if not torch.allclose(covariance, covariance.T):
        raise ValueError("Covariance must be symmetric.")


def repair_gaussian_covariance(covariance: Tensor, *, atol: float) -> Tensor:
    """Clip negative eigenvalues within an explicit absolute error budget.

    Intended for roundoff in dense Gaussian posterior covariance matrices.
    The tolerance is in covariance units (spectral norm); choose it using
    the numerical scale of the original covariance computation. Material
    indefiniteness is rejected. No positive diagonal jitter is introduced.
    """
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative.")
    if (
        covariance.ndim != 2
        or covariance.shape[0] != covariance.shape[1]
        or covariance.shape[0] == 0
        or not covariance.is_floating_point()
    ):
        raise ValueError("Expected a nonempty floating square covariance.")
    if not torch.isfinite(covariance).all():
        raise ValueError("Covariance must be finite.")
    skew = (covariance - covariance.T) / 2
    if torch.linalg.matrix_norm(skew, ord=2) > atol:
        raise ValueError("Covariance asymmetry exceeds the repair tolerance.")
    symmetric = (covariance + covariance.T) / 2
    eigenvalues, vectors = torch.linalg.eigh(symmetric)
    if eigenvalues[0] < -atol:
        raise ValueError(
            f"Covariance is indefinite beyond tolerance: {eigenvalues[0].item():.6g} < {-atol:.6g}."
        )
    if eigenvalues[0] >= 0:
        return symmetric
    repaired = (vectors * eigenvalues.clamp_min(0)) @ vectors.T
    return (repaired + repaired.T) / 2


def condition_gaussian_equalities(
    mean: Tensor, covariance: Tensor, matrix: Tensor, target: Tensor
) -> tuple[Tensor, Tensor]:
    """Condition on exact linear equalities A z=b with nonsingular A Sigma A^T.

    Returns possibly singular Gaussian moments. No diagonal jitter is added
    to the constrained covariance, since it would relax the equality.
    """
    _validate_gaussian(mean, covariance)
    if matrix.ndim != 2 or matrix.shape[1] != mean.numel() or matrix.shape[0] == 0:
        raise ValueError("Expected a nonempty constraint matrix (m, n).")
    if target.shape != (matrix.shape[0],):
        raise ValueError("Target must match constraint rows.")
    if any(t.dtype != mean.dtype or t.device != mean.device for t in (matrix, target)):
        raise ValueError("Constraint tensors must match mean dtype and device.")
    if not torch.isfinite(matrix).all() or not torch.isfinite(target).all():
        raise ValueError("Constraints must be finite.")
    tolerance = 100 * torch.finfo(mean.dtype).eps * covariance.abs().max().clamp_min(1)
    if torch.linalg.eigvalsh(covariance).min() < -tolerance:
        raise ValueError("Covariance must be positive semidefinite.")
    cross = covariance @ matrix.T
    factor, info = torch.linalg.cholesky_ex(matrix @ cross)
    if info.item() != 0:
        raise ValueError("Constraint covariance must be positive definite.")
    gain = torch.cholesky_solve(cross.T, factor).T
    updated = mean + gain @ (target - matrix @ mean)
    remaining = covariance - gain @ cross.T
    return updated, (remaining + remaining.T) / 2


def sample_truncated_gaussian(
    mean: Tensor,
    covariance: Tensor,
    matrix: Tensor,
    lower: Tensor,
    *,
    num_samples: int,
    max_draws: int = 100_000,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Independent rejection draws conditional on finite inequalities A z >= b.

    Intended for small, non-rare constraint sets. Raises if the draw budget
    is exhausted; never silently returns infeasible or fewer samples.
    """
    _validate_gaussian(mean, covariance)
    if matrix.ndim != 2 or matrix.shape[1] != mean.numel() or matrix.shape[0] == 0:
        raise ValueError("Expected a nonempty constraint matrix (m, n).")
    if lower.shape != (matrix.shape[0],):
        raise ValueError("Lower bounds must match constraint rows.")
    if any(t.dtype != mean.dtype or t.device != mean.device for t in (matrix, lower)):
        raise ValueError("Constraint tensors must match mean dtype and device.")
    if not torch.isfinite(matrix).all() or not torch.isfinite(lower).all():
        raise ValueError("Constraints must be finite.")
    if type(num_samples) is not int or type(max_draws) is not int:
        raise ValueError("Sample and draw counts must be integers.")
    if not 0 < num_samples <= max_draws:
        raise ValueError("Require 0 < num_samples <= max_draws.")
    factor, info = torch.linalg.cholesky_ex(covariance)
    if info.item() != 0:
        raise ValueError("Rejection sampling requires positive definite covariance.")
    accepted = []
    count = 0
    for start in range(0, max_draws, 1024):
        size = min(1024, max_draws - start)
        noise = torch.randn(
            size, mean.numel(), dtype=mean.dtype, device=mean.device, generator=generator
        )
        draws = mean + noise @ factor.T
        valid = draws[(draws @ matrix.T >= lower).all(dim=-1)]
        accepted.append(valid)
        count += valid.shape[0]
        if count >= num_samples:
            return torch.cat(accepted)[:num_samples]
    raise RuntimeError("Truncated Gaussian draw budget exhausted.")


def probit_expected_log_likelihood(
    mean: Tensor, variance: Tensor, lower: Tensor, *, softness: float, samples: Tensor
) -> Tensor:
    """Monte Carlo E_q log Phi((z-lower)/softness), with supplied standard-normal draws.

    Samples have shape (num_samples, *mean.shape). Return one expected log
    likelihood per latent marginal; caller combines with other terms and KL.
    """
    if not math.isfinite(softness) or softness <= 0:
        raise ValueError("Probit softness must be finite and positive.")
    if not mean.is_floating_point() or variance.shape != mean.shape:
        raise ValueError("Mean and variance must have matching floating shapes.")
    if lower.shape != mean.shape or samples.ndim != mean.ndim + 1:
        raise ValueError("Threshold or sample shape does not match.")
    if samples.shape[1:] != mean.shape or samples.shape[0] == 0:
        raise ValueError("Expected nonempty standard-normal samples.")
    tensors = (mean, variance, lower, samples)
    if any(t.dtype != mean.dtype or t.device != mean.device for t in tensors):
        raise ValueError("All tensors must share dtype and device.")
    if not all(torch.isfinite(t).all() for t in tensors) or (variance <= 0).any():
        raise ValueError("Expected finite inputs and positive variance.")
    z = mean + variance.sqrt() * samples
    return torch.special.log_ndtr((z - lower) / softness).mean(dim=0)
