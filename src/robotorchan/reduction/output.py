"""Output-space reducers for high-dimensional GP outcomes."""

from __future__ import annotations

from typing import Protocol

import torch
from botorch.posteriors import Posterior
from botorch.posteriors.gpytorch import GPyTorchPosterior
from botorch.posteriors.transformed import TransformedPosterior
from gpytorch.distributions import MultitaskMultivariateNormal
from torch import Tensor

from robotorchan.reduction.base import OutputReducer


class _Decoder(Protocol):
    @property
    def input_dim(self) -> int: ...

    @property
    def output_dim(self) -> int: ...

    def inverse_transform(self, Y: Tensor, /) -> Tensor: ...


def joint_covariance(posterior: Posterior) -> Tensor:
    """Materialize covariance in candidate-major order [..., q*m, q*m]."""
    if isinstance(posterior, LinearOutputPosterior):
        return posterior.covariance_matrix
    if type(posterior) is not GPyTorchPosterior:
        raise NotImplementedError("Use a standard Gaussian posterior with exact joint moments.")
    dist = posterior.distribution
    if isinstance(dist, MultitaskMultivariateNormal):
        # Paired public indices normalize both task-major and interleaved layouts.
        q, m = dist.event_shape
        i = torch.arange(q, device=posterior.device).repeat_interleave(m)
        j = torch.arange(m, device=posterior.device).repeat(q)
        return dist[..., i, j].covariance_matrix
    return dist.covariance_matrix


class LinearOutputPosterior(TransformedPosterior):
    """Posterior restored from a latent linear-output posterior.

    Base samples and latent sampling are delegated to the wrapped posterior so
    BoTorch samplers retain common-random-number behavior. Samples are mapped
    back to the original output space through the reducer inverse transform.
    Gaussian multitask marginals include cross-output covariance. Other
    posterior types must have independent latent outputs.
    """

    def __init__(
        self,
        posterior: Posterior,
        reducer: _Decoder,
        decoder: Tensor,
    ) -> None:
        super().__init__(posterior, sample_transform=reducer.inverse_transform)
        self.latent_posterior = posterior
        self._reducer = reducer
        self._decoder = decoder

        latent_shape = posterior.mean.shape
        if latent_shape[-1] != reducer.output_dim:
            raise ValueError(
                "Latent posterior output dimension does not match the fitted reducer: "
                f"expected {reducer.output_dim}, got {latent_shape[-1]}."
            )
        if decoder.shape != torch.Size([reducer.output_dim, reducer.input_dim]):
            raise ValueError(
                "Decoder must have shape "
                f"[{reducer.output_dim}, {reducer.input_dim}], got {tuple(decoder.shape)}."
            )

    @property
    def batch_shape(self) -> torch.Size:
        """Batch shape used by BoTorch cached Monte Carlo samplers."""
        return self.latent_posterior.batch_shape

    @property
    def mean(self) -> Tensor:
        return self._reducer.inverse_transform(self.latent_posterior.mean)

    @property
    def variance(self) -> Tensor:
        if type(self.latent_posterior) is GPyTorchPosterior:
            dist = self.latent_posterior.distribution
            if isinstance(dist, MultitaskMultivariateNormal):
                blocks = dist.to_data_independent_dist(jitter_val=0.0).covariance_matrix
                return ((blocks @ self._decoder) * self._decoder).sum(-2).clamp_min(0)
        latent_variance = self.latent_posterior.variance
        return latent_variance @ self._decoder.square()

    def projected_covariance(self, weights: Tensor) -> Tensor:
        """Joint covariance after the same scalar linear functional at every design."""
        if (
            weights.shape != (self._decoder.size(-1),)
            or weights.device != self._decoder.device
            or weights.dtype != self._decoder.dtype
            or not torch.isfinite(weights).all()
        ):
            raise ValueError("Expected finite weights matching the decoded output width.")
        vector = self._decoder @ weights
        q, rank = self.latent_posterior.mean.shape[-2:]
        cov = joint_covariance(self.latent_posterior)
        blocks = cov.reshape(*cov.shape[:-2], q, rank, q, rank).transpose(-3, -2)
        return (blocks @ vector) @ vector

    @property
    def covariance_matrix(self) -> Tensor:
        """Dense joint curve covariance, computed only on explicit request."""
        q, rank = self.latent_posterior.mean.shape[-2:]
        cov = joint_covariance(self.latent_posterior)
        blocks = cov.reshape(*cov.shape[:-2], q, rank, q, rank).transpose(-3, -2)
        decoded = self._decoder.T @ blocks @ self._decoder
        width = q * self._decoder.size(-1)
        return decoded.transpose(-3, -2).reshape(*cov.shape[:-2], width, width)

    def _extended_shape(
        self,
        sample_shape: torch.Size = torch.Size(),  # noqa: B008
    ) -> torch.Size:
        latent_shape = sample_shape + self.latent_posterior.mean.shape
        return torch.Size((*latent_shape[:-1], self._reducer.input_dim))


class OutputPCAReducer(OutputReducer):
    """Principal-component reduction for high-dimensional outcomes.

    Args:
        n_components: Number of principal components to retain.
        center: Whether to subtract the training-outcome mean before projection.
    """

    def __init__(self, n_components: int, *, center: bool = True) -> None:
        super().__init__()
        if n_components <= 0:
            raise ValueError("n_components must be a positive integer.")
        self.n_components = int(n_components)
        self.center = center
        self.register_buffer("mean", None)
        self.register_buffer("components", None)
        self.register_buffer("explained_variance", None)
        self.register_buffer("explained_variance_ratio", None)

    def _fit_2d(self, X: Tensor, Y: Tensor | None) -> int:
        del Y
        max_components = min(X.shape)
        if self.n_components > max_components:
            raise ValueError(
                f"n_components={self.n_components} exceeds the PCA limit {max_components}."
            )

        mean = X.mean(dim=0) if self.center else torch.zeros_like(X[0])
        centered = X - mean
        _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)

        components = vh[: self.n_components].transpose(-2, -1).contiguous()
        denominator = max(X.shape[0] - 1, 1)
        variances = singular_values.square() / denominator
        total_variance = variances.sum()
        retained_variance = variances[: self.n_components]
        if total_variance > 0:
            ratio = retained_variance / total_variance
        else:
            ratio = torch.zeros_like(retained_variance)

        self.mean = mean
        self.components = components
        self.explained_variance = retained_variance
        self.explained_variance_ratio = ratio
        return self.n_components

    def _transform_2d(self, X: Tensor) -> Tensor:
        assert self.mean is not None
        assert self.components is not None
        centered = X - self.mean if self.center else X
        return centered @ self.components

    def _inverse_transform_2d(self, Y: Tensor) -> Tensor:
        assert self.mean is not None
        assert self.components is not None
        restored = Y @ self.components.transpose(-2, -1)
        if self.center:
            restored = restored + self.mean
        return restored

    def restore_posterior(self, posterior: Posterior) -> Posterior:
        self._check_fitted()
        assert self.components is not None
        decoder = self.components.transpose(-2, -1)
        return LinearOutputPosterior(
            posterior=posterior,
            reducer=self,
            decoder=decoder,
        )


class OutputPLSReducer(OutputReducer):
    """Supervised PLS-style reduction for high-dimensional outcomes.

    Args:
        n_components: Number of supervised latent output components.
        center: Whether to center outcomes and predictors during fitting.
        eps: Numerical threshold for degenerate components.
    """

    def __init__(
        self,
        n_components: int,
        *,
        center: bool = True,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        if n_components <= 0:
            raise ValueError("n_components must be a positive integer.")
        if eps <= 0:
            raise ValueError("eps must be positive.")
        self.n_components = int(n_components)
        self.center = center
        self.eps = float(eps)
        self.register_buffer("output_mean", None)
        self.register_buffer("predictor_mean", None)
        self.register_buffer("weights", None)
        self.register_buffer("loadings", None)
        self.register_buffer("rotation", None)
        self.register_buffer("decoder", None)

    def _fit_2d(self, X: Tensor, Y: Tensor | None) -> int:
        if Y is None:
            raise ValueError("OutputPLSReducer requires paired predictor data X.")
        if Y.ndim != 2:
            raise ValueError("OutputPLSReducer expects paired predictors with shape [n, d].")

        max_components = min(X.shape[0] - 1, X.shape[-1])
        if self.n_components > max_components:
            raise ValueError(
                f"n_components={self.n_components} exceeds the PLS limit {max_components}."
            )

        output_mean = X.mean(dim=0) if self.center else torch.zeros_like(X[0])
        predictor_mean = Y.mean(dim=0) if self.center else torch.zeros_like(Y[0])
        output_centered = X - output_mean
        predictor_centered = Y - predictor_mean
        output_residual = output_centered.clone()
        predictor_residual = predictor_centered.clone()

        weights: list[Tensor] = []
        loadings: list[Tensor] = []
        for _ in range(self.n_components):
            cross_covariance = output_residual.transpose(-2, -1) @ predictor_residual
            left_vectors, singular_values, _ = torch.linalg.svd(
                cross_covariance,
                full_matrices=False,
            )
            if singular_values.numel() == 0 or singular_values[0] <= self.eps:
                raise ValueError("PLS could not extract the requested number of components.")

            weight = left_vectors[:, 0]
            score = output_residual @ weight
            score_norm = score.square().sum()
            if score_norm <= self.eps:
                raise ValueError("PLS encountered a degenerate latent score.")

            output_loading = (output_residual.transpose(-2, -1) @ score) / score_norm
            predictor_loading = (predictor_residual.transpose(-2, -1) @ score) / score_norm

            output_residual = output_residual - score.unsqueeze(-1) * output_loading.unsqueeze(0)
            predictor_residual = predictor_residual - score.unsqueeze(
                -1
            ) * predictor_loading.unsqueeze(0)
            weights.append(weight)
            loadings.append(output_loading)

        weight_matrix = torch.stack(weights, dim=-1)
        loading_matrix = torch.stack(loadings, dim=-1)
        inner = loading_matrix.transpose(-2, -1) @ weight_matrix
        rotation = weight_matrix @ torch.linalg.pinv(inner)
        latent_scores = output_centered @ rotation
        decoder = torch.linalg.pinv(latent_scores) @ output_centered

        self.output_mean = output_mean
        self.predictor_mean = predictor_mean
        self.weights = weight_matrix
        self.loadings = loading_matrix
        self.rotation = rotation
        self.decoder = decoder
        return self.n_components

    def _transform_2d(self, X: Tensor) -> Tensor:
        assert self.output_mean is not None
        assert self.rotation is not None
        centered = X - self.output_mean if self.center else X
        return centered @ self.rotation

    def _inverse_transform_2d(self, Y: Tensor) -> Tensor:
        assert self.output_mean is not None
        assert self.decoder is not None
        restored = Y @ self.decoder
        if self.center:
            restored = restored + self.output_mean
        return restored

    def restore_posterior(self, posterior: Posterior) -> Posterior:
        self._check_fitted()
        assert self.decoder is not None
        return LinearOutputPosterior(
            posterior=posterior,
            reducer=self,
            decoder=self.decoder,
        )
