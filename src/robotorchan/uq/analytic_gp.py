"""Closed-form latent Gaussian-input moments of a supported exact RBF GP."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from botorch.models import SingleTaskGP
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.means import ConstantMean, ZeroMean
from torch import Tensor
from torch.distributions import Distribution

from robotorchan.uq.quadrature import _reference_law


@dataclass(frozen=True)
class AnalyticGPResult:
    """Moments over the Gaussian input law and the fitted GP posterior."""

    mean: Tensor
    variance: Tensor
    input_variance: Tensor
    conditional_variance: Tensor
    observation_noise: bool


def _expected_rbf(points: Tensor, loc: Tensor, cov: Tensor, widths: Tensor) -> Tensor:
    # E exp(-0.5 * (X-t)^T diag(widths)^-1 (X-t)).
    factor = torch.linalg.cholesky(cov + torch.diag(widths))
    difference = (points - loc).reshape(-1, len(loc))
    whitened = torch.linalg.solve_triangular(factor, difference.mT, upper=False)
    log_ratio = 0.5 * widths.log().sum() - factor.diag().log().sum()
    result = torch.exp(log_ratio - 0.5 * whitened.square().sum(dim=0))
    return result.reshape(points.shape[:-1])


def _nonnegative(value: Tensor, reference: Tensor) -> Tensor:
    tolerance = 100 * torch.finfo(value.dtype).eps * reference.abs().clamp_min(1)
    if not torch.isfinite(value) or value < -tolerance:
        raise ValueError("Analytic variance is materially negative or nonfinite.")
    return value.clamp_min(0)


def analytic_gp_propagate(
    model: SingleTaskGP,
    input_distribution: Distribution | Sequence[Distribution],
    *,
    include_model_uncertainty: bool = True,
    observation_noise: bool = False,
    max_train_points: int = 512,
) -> AnalyticGPResult:
    """Integrate an untransformed scalar SingleTaskGP with an RBF covariance.

    Supported: native exact SingleTaskGP, constant/zero mean, isotropic or
    ARD RBF (optionally ScaleKernel), scalar GaussianLikelihood noise, and
    independent or correlated Gaussian inputs. No transforms or custom
    models/kernels are silently approximated. The result contains exact
    moments up to floating-point error, not a Gaussianity assumption or
    predictive quantiles. Work is quadratic/cubic in training set size.
    """
    if type(model) is not SingleTaskGP or model.training or model.num_outputs != 1:
        raise ValueError("Expected an evaluation-mode scalar native SingleTaskGP.")
    if (
        getattr(model, "input_transform", None) is not None
        or getattr(model, "outcome_transform", None) is not None
    ):
        raise ValueError("Analytic GP propagation requires no input or outcome transforms.")
    if type(model.likelihood) is not GaussianLikelihood:
        raise ValueError("Analytic GP propagation requires scalar GaussianLikelihood noise.")
    if type(model.mean_module) not in (ConstantMean, ZeroMean):
        raise ValueError("Analytic GP propagation requires a constant or zero mean.")
    if observation_noise and not include_model_uncertainty:
        raise ValueError("observation_noise requires include_model_uncertainty.")
    X = model.train_inputs[0]
    y = model.train_targets
    if X.ndim != 2 or y.shape != X.shape[:1] or len(X) < 1:
        raise ValueError("Expected unbatched scalar GP training data.")
    if max_train_points < 1 or len(X) > max_train_points:
        raise ValueError("Training size exceeds max_train_points.")
    loc, scale, families = _reference_law(input_distribution)
    if any(family != "normal" for family in families) or loc.shape != X.shape[1:]:
        raise ValueError("Expected a Gaussian input law matching the GP input dimension.")
    if loc.device != X.device or loc.dtype != X.dtype:
        raise ValueError("Input law must match the GP dtype and device.")
    with torch.no_grad():
        kernel = model.covar_module
        amplitude = X.new_ones(())
        if type(kernel) is ScaleKernel:
            if kernel.outputscale.numel() != 1 or kernel.active_dims is not None:
                raise ValueError("Expected an unbatched scalar ScaleKernel without active_dims.")
            amplitude = kernel.outputscale.reshape(())
            kernel = kernel.base_kernel
        if type(kernel) is not RBFKernel or kernel.active_dims is not None or kernel.batch_shape:
            raise ValueError("Analytic GP propagation requires an unbatched full-input RBFKernel.")
        length = kernel.lengthscale.reshape(-1)
        if length.numel() not in (1, X.shape[1]):
            raise ValueError("RBF lengthscales must be scalar or match the input dimension.")
        noise = model.likelihood.noise
        if noise.numel() != 1:
            raise ValueError("Expected one constant observation noise variance.")

        # Work in double precision to reduce cancellation in variance calculations.
        train = X.double()
        target = y.double()
        loc = loc.double()
        scale = scale.double()
        covariance = scale @ scale.mT
        widths = length.double().expand(X.shape[1]).square()
        amplitude = amplitude.double()
        noise = noise.double().reshape(())
        mean = model.mean_module(X).reshape(-1)[0].double()
        if (
            not torch.isfinite(widths).all()
            or not torch.isfinite(amplitude + noise + mean)
            or not torch.isfinite(covariance).all()
            or not torch.isfinite(loc).all()
            or (widths <= 0).any()
            or amplitude <= 0
            or noise <= 0
        ):
            raise ValueError("Analytic GP requires finite positive kernel and noise parameters.")
        difference = train[:, None, :] - train[None, :, :]
        distance = (difference.square() / widths).sum(dim=-1)
        covariance_train = amplitude * torch.exp(-0.5 * distance)
        covariance_train.diagonal().add_(noise)
        factor = torch.linalg.cholesky(covariance_train)
        alpha = torch.cholesky_solve((target - mean)[:, None], factor).squeeze(-1)

        q = amplitude * _expected_rbf(train, loc, covariance, widths)
        midpoint = (train[:, None, :] + train[None, :, :]) / 2
        Q = (
            amplitude.square()
            * torch.exp(-0.25 * distance)
            * _expected_rbf(midpoint, loc, covariance, widths / 2)
        )
        delta = q @ alpha
        second = alpha @ Q @ alpha
        input_variance = _nonnegative(second - delta.square(), second)
        conditional = train.new_zeros(())
        if include_model_uncertainty:
            reduction = torch.cholesky_solve(Q, factor).trace()
            conditional = _nonnegative(amplitude - reduction, amplitude)
            if observation_noise:
                conditional = conditional + noise
        return AnalyticGPResult(
            (mean + delta).to(X),
            (input_variance + conditional).to(X),
            input_variance.to(X),
            conditional.to(X),
            observation_noise,
        )
