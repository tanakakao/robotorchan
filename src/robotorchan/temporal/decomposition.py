"""Exact conditional moments of independent additive GP prior components."""

from dataclasses import dataclass
from typing import Literal

import torch
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.distributions import MultivariateNormal
from gpytorch.kernels import AdditiveKernel
from gpytorch.likelihoods import FixedNoiseGaussianLikelihood, GaussianLikelihood
from torch import Tensor


@dataclass(frozen=True)
class AdditiveComponentPosterior:
    """Joint latent component moments, with component-major covariance blocks.

    mean has shape (c, q); covariance has shape (c, q, c, q).
    baseline is the deterministic prior mean (including outcome offset).
    Components exclude observation noise. Sum jointly sampled components,
    not independently sampled marginal distributions.
    """

    mean: Tensor
    covariance: Tensor
    baseline: Tensor

    @property
    def variance(self) -> Tensor:
        """Marginal component variances, shape (c, q)."""
        return self.covariance.reshape(self.mean.numel(), -1).diagonal().reshape_as(self.mean)

    @property
    def total_mean(self) -> Tensor:
        """Reconstructed latent mean, shape (q,)."""
        return self.baseline + self.mean.sum(dim=0)

    @property
    def total_covariance(self) -> Tensor:
        """Reconstructed latent covariance including all cross terms."""
        return self.covariance.sum(dim=(0, 2))

    def rsample(self, sample_shape: torch.Size | None = None) -> Tensor:
        """Draw correlated component trajectories, shape (*sample_shape, c, q).

        Use an eigendecomposition to handle singular PSD matrices, including
        repeated prediction coordinates. Roundoff-level negative eigenvalues
        are clipped; materially indefinite covariances raise an error.
        """
        shape = torch.Size() if sample_shape is None else sample_shape
        flat = self.covariance.reshape(self.mean.numel(), -1)
        eigenvalues, vectors = torch.linalg.eigh(flat)
        tolerance = 100 * torch.finfo(flat.dtype).eps * flat.shape[0] * eigenvalues.abs().max()
        if (eigenvalues < -tolerance).any():
            raise RuntimeError("component covariance is not positive semidefinite")
        root = vectors * eigenvalues.clamp_min(0).sqrt()
        noise = torch.randn(*shape, self.mean.numel(), dtype=flat.dtype, device=flat.device)
        return (noise @ root.T + self.mean.flatten()).reshape(*shape, *self.mean.shape)


def additive_component_posterior(
    model: SingleTaskGP,
    X: Tensor,
    *,
    outcome_space: Literal["original", "transformed"] = "original",
) -> AdditiveComponentPosterior:
    """Condition top-level additive kernels of an unbatched scalar exact GP.

    A top-level AdditiveKernel represents independent zero-mean prior
    components. A child product is one component. Current training state,
    rather than constructor snapshots, supplies observations. Gaussian and
    fixed Gaussian noise are supported. Input transforms are rejected;
    transform coordinates explicitly before constructing the GP instead.
    Original outcome units support no transform or ordinary Standardize.
    Dense Cholesky solves are used without adding implicit jitter.
    """
    if not isinstance(model, SingleTaskGP) or model.num_outputs != 1 or model.batch_shape:
        raise ValueError("an unbatched scalar SingleTaskGP is required")
    if not isinstance(model.covar_module, AdditiveKernel):
        raise ValueError("covar_module must be a top-level AdditiveKernel")
    if getattr(model, "input_transform", None) is not None:
        raise ValueError("input transforms are not supported; transform coordinates explicitly")
    if not isinstance(model.likelihood, (GaussianLikelihood, FixedNoiseGaussianLikelihood)):
        raise ValueError("Gaussian observation noise is required")
    if outcome_space not in ("original", "transformed"):
        raise ValueError("unknown outcome_space")
    transform = getattr(model, "outcome_transform", None)
    if outcome_space == "original" and transform is not None and type(transform) is not Standardize:
        raise ValueError("original units require no transform or Standardize")
    train_x = model.train_inputs[0]
    train_y = model.train_targets
    if X.ndim != 2 or not len(X) or X.shape[-1] != train_x.shape[-1]:
        raise ValueError("X must have shape (q, d)")
    if X.dtype != train_x.dtype or X.device != train_x.device:
        raise ValueError("X must match training dtype and device")
    if not torch.isfinite(X).all():
        raise ValueError("X must be finite")
    if model.training:
        raise ValueError("model must be in eval mode")
    prior = MultivariateNormal(model.mean_module(train_x), model.covar_module(train_x))
    observed = model.likelihood(prior)
    factor = torch.linalg.cholesky(observed.covariance_matrix)
    residual = train_y - prior.mean
    alpha = torch.cholesky_solve(residual[:, None], factor).squeeze(-1)
    components = tuple(model.covar_module.kernels)
    cross = torch.stack([kernel(train_x, X).to_dense() for kernel in components])
    means = torch.einsum("cnq,n->cq", cross, alpha)
    whitened = torch.linalg.solve_triangular(
        factor, cross.permute(1, 0, 2).reshape(len(train_x), -1), upper=False
    )
    prior_covariance = torch.block_diag(*(kernel(X).to_dense() for kernel in components))
    covariance = prior_covariance - whitened.T @ whitened
    covariance = (covariance + covariance.T) * 0.5
    baseline = model.mean_module(X)
    if outcome_space == "original" and transform is not None:
        scale = transform.stdvs.reshape(())
        means = means * scale
        covariance = covariance * scale.square()
        baseline = baseline * scale + transform.means.reshape(())
    c, q = means.shape
    return AdditiveComponentPosterior(means, covariance.reshape(c, q, c, q), baseline)
