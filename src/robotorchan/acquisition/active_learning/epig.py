"""Expected Predictive Information Gain for Gaussian regression."""

from __future__ import annotations

from collections.abc import Callable

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models.model import Model
from botorch.posteriors.ensemble import EnsemblePosterior
from botorch.utils.transforms import concatenate_pending_points
from torch import Tensor


class ExpectedPredictiveInformationGain(AcquisitionFunction):
    """EPIG between one candidate and a target input distribution.

    This implementation uses the mutual information of jointly Gaussian noisy
    observations. The target distribution is represented by a finite set of
    target points and optional non-negative integration weights.
    """

    def __init__(
        self,
        model: Model,
        target_X: Tensor,
        *,
        observation_noise: float | Tensor = 0.0,
        target_weights: Tensor | None = None,
    ) -> None:
        super().__init__(model=model)
        self.X_pending = None
        if target_X.ndim != 2:
            raise ValueError("target_X must have shape (n_target, d).")
        if target_X.shape[-2] == 0:
            raise ValueError("target_X must contain at least one target point.")
        self.register_buffer("target_X", target_X)
        self.register_buffer("observation_noise", torch.as_tensor(observation_noise))
        if target_weights is not None:
            if target_weights.ndim != 1 or target_weights.shape[0] != target_X.shape[-2]:
                raise ValueError("target_weights must have shape (n_target,).")
            if (target_weights < 0).any() or target_weights.sum() <= 0:
                raise ValueError("target_weights must be non-negative with positive sum.")
        self.register_buffer("target_weights", target_weights)

    def forward(self, X: Tensor) -> Tensor:
        """Evaluate Gaussian-regression EPIG for q=1 candidates."""
        if X.shape[-2] != 1:
            raise ValueError("ExpectedPredictiveInformationGain supports q=1.")
        if self.model.num_outputs != 1:
            raise ValueError("ExpectedPredictiveInformationGain requires a single-output model.")
        if getattr(self.model, "_is_ensemble", False):
            raise ValueError(
                "ExpectedPredictiveInformationGain does not yet support ensemble posteriors."
            )

        target_X = self.target_X.to(dtype=X.dtype, device=X.device)
        n_target = target_X.shape[-2]
        candidate = X.squeeze(-2)
        expanded_candidate = candidate.unsqueeze(-2).expand(*candidate.shape[:-1], n_target, -1)
        expanded_target = target_X.expand(*candidate.shape[:-1], n_target, target_X.shape[-1])
        pair_X = torch.stack((expanded_candidate, expanded_target), dim=-2)
        posterior = self.model.posterior(pair_X)
        if isinstance(posterior, EnsemblePosterior):
            raise ValueError(
                "ExpectedPredictiveInformationGain does not yet support ensemble posteriors."
            )
        covariance = posterior.mvn.covariance_matrix

        noise = self.observation_noise.to(dtype=X.dtype, device=X.device).clamp_min(0.0)
        var_candidate = covariance[..., 0, 0] + noise
        var_target = covariance[..., 1, 1] + noise
        covariance_ct = covariance[..., 0, 1]
        rho_sq = covariance_ct.square() / (var_candidate * var_target).clamp_min(
            torch.finfo(X.dtype).tiny
        )
        rho_sq = rho_sq.clamp(min=0.0, max=1.0 - torch.finfo(X.dtype).eps)
        information = -0.5 * torch.log1p(-rho_sq)

        if self.target_weights is None:
            return information.mean(dim=-1)
        weights = self.target_weights.to(dtype=X.dtype, device=X.device)
        weights = weights / weights.sum()
        return (information * weights).sum(dim=-1)


class qExpectedPredictiveInformationGain(ExpectedPredictiveInformationGain):
    """Mean marginal Gaussian EPIG across q candidates, not joint information gain."""

    @concatenate_pending_points
    def forward(self, X: Tensor) -> Tensor:
        if X.shape[-2] < 1:
            raise ValueError("qExpectedPredictiveInformationGain requires q >= 1.")
        marginal = super().forward(X.unsqueeze(-2))
        return marginal.mean(dim=-1)


class qJointExpectedPredictiveInformationGain(ExpectedPredictiveInformationGain):
    """Joint Gaussian information gain between a candidate batch and target points."""

    def __init__(
        self,
        model: Model,
        target_X: Tensor,
        *,
        observation_noise: float | Tensor = 0.0,
        target_weights: Tensor | None = None,
        candidate_noise_function: Callable[[Tensor], Tensor] | None = None,
        target_noise_function: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        super().__init__(
            model, target_X, observation_noise=observation_noise, target_weights=target_weights
        )
        self.candidate_noise_function = candidate_noise_function
        self.target_noise_function = target_noise_function

    @concatenate_pending_points
    def forward(self, X: Tensor) -> Tensor:
        return self._joint_information(X)

    def _joint_information(self, X: Tensor) -> Tensor:
        q = X.shape[-2]
        if q < 1:
            raise ValueError("qJointExpectedPredictiveInformationGain requires q >= 1.")
        if self.model.num_outputs != 1:
            raise ValueError("Joint EPIG requires a single-output model.")
        if getattr(self.model, "_is_ensemble", False):
            raise ValueError("Joint EPIG does not support ensemble posteriors.")

        target_X = self.target_X.to(dtype=X.dtype, device=X.device)
        n_target = target_X.shape[-2]
        candidate_X = X.unsqueeze(-3).expand(*X.shape[:-2], n_target, q, X.shape[-1])
        target_batch = target_X.expand(*X.shape[:-2], n_target, X.shape[-1])
        joint_X = torch.cat((candidate_X, target_batch.unsqueeze(-2)), dim=-2)
        posterior = self.model.posterior(joint_X)
        if isinstance(posterior, EnsemblePosterior):
            raise ValueError("Joint EPIG does not support ensemble posteriors.")
        covariance = posterior.mvn.covariance_matrix
        noise = self.observation_noise.to(dtype=X.dtype, device=X.device)
        if noise.numel() != 1 or not torch.isfinite(noise).all() or (noise < 0).any():
            raise ValueError("Joint EPIG requires finite non-negative scalar observation noise.")
        candidate_cov = covariance[..., :q, :q]
        candidate_noise = (
            noise.expand(X.shape[:-1])
            if self.candidate_noise_function is None
            else self.candidate_noise_function(X)
        )
        target_noise = (
            noise.expand(target_X.shape[:-1])
            if self.target_noise_function is None
            else self.target_noise_function(target_X)
        )
        for values, points in ((candidate_noise, X), (target_noise, target_X)):
            if (
                values.shape != points.shape[:-1]
                or values.device != points.device
                or values.dtype != points.dtype
                or not torch.isfinite(values).all()
                or (values < 0).any()
            ):
                raise ValueError("noise functions must return finite nonnegative point variances")
        candidate_cov = candidate_cov + torch.diag_embed(candidate_noise).unsqueeze(-3)
        cross_cov = covariance[..., :q, q].unsqueeze(-1)
        target_var = covariance[..., q, q] + target_noise
        factor = torch.linalg.cholesky(candidate_cov)
        explained = (
            (cross_cov.transpose(-2, -1) @ torch.cholesky_solve(cross_cov, factor))
            .squeeze(-1)
            .squeeze(-1)
        )
        residual = (target_var - explained).clamp_min(torch.finfo(X.dtype).tiny)
        information = 0.5 * (target_var / residual).log()
        if self.target_weights is None:
            return information.mean(dim=-1)
        weights = self.target_weights.to(dtype=X.dtype, device=X.device)
        return (information * (weights / weights.sum())).sum(dim=-1)


class qConditionalExpectedPredictiveInformationGain(qJointExpectedPredictiveInformationGain):
    """Incremental joint EPIG of X conditioned on pending candidate observations."""

    def __init__(
        self,
        model: Model,
        target_X: Tensor,
        X_pending: Tensor | None = None,
        *,
        observation_noise: float | Tensor = 0.0,
        target_weights: Tensor | None = None,
    ) -> None:
        super().__init__(
            model,
            target_X,
            observation_noise=observation_noise,
            target_weights=target_weights,
        )
        del self.X_pending
        self.register_buffer("X_pending", None)
        self.set_X_pending(X_pending)

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        """Update pending locations using the BoTorch acquisition API."""
        if X_pending is not None:
            if X_pending.ndim != 2 or X_pending.shape[-1] != self.target_X.shape[-1]:
                raise ValueError("X_pending must have shape (n_pending, d).")
            X_pending = X_pending.detach().clone()
        self.X_pending = X_pending

    def forward(self, X: Tensor) -> Tensor:
        if X.shape[-2] < 1:
            raise ValueError("qConditionalExpectedPredictiveInformationGain requires q >= 1.")
        if self.X_pending is None or self.X_pending.shape[-2] == 0:
            return self._joint_information(X)
        pending = self.X_pending.to(dtype=X.dtype, device=X.device)
        pending = pending.expand(*X.shape[:-2], *pending.shape)
        joint = torch.cat((pending, X), dim=-2)
        return self._joint_information(joint) - self._joint_information(pending)
