"""BoTorch adapter for fixed external predictive function ensembles."""

from collections.abc import Callable

import torch
from botorch.models.model import Model
from botorch.posteriors.ensemble import EnsemblePosterior
from torch import Tensor

from robotorchan.models.non_gp.posterior import make_ensemble_posterior


class ExternalPhysicsEnsemble(Model):
    """Expose joint latent predictions from fitted external physical models.

    The callback maps (..., q, d) to (..., s, q, m). Each member must
    represent a coherent function across query points, with fixed member
    identities during acquisition optimization. Training is external.
    Input gradients are preserved if the callback is differentiable.
    """

    def __init__(
        self, predict_members: Callable[[Tensor], Tensor], *, num_outputs: int = 1
    ) -> None:
        super().__init__()
        if type(num_outputs) is not int or num_outputs < 1:
            raise ValueError("Require a positive integer number of outputs.")
        self.predict_members = predict_members
        self._num_outputs = num_outputs

    @property
    def num_outputs(self) -> int:
        return self._num_outputs

    @property
    def batch_shape(self) -> torch.Size:
        return torch.Size()

    def posterior(
        self,
        X: Tensor,
        output_indices: list[int] | None = None,
        observation_noise: bool | Tensor = False,
        posterior_transform=None,
        **kwargs,
    ) -> EnsemblePosterior:
        if observation_noise is not False or posterior_transform is not None:
            raise NotImplementedError("Only untransformed latent predictions are supported.")
        if X.ndim < 2 or X.numel() == 0 or not X.is_floating_point():
            raise ValueError("Expected nonempty floating inputs (..., q, d).")
        if not torch.isfinite(X).all():
            raise ValueError("Inputs must be finite.")
        values = self.predict_members(X)
        if (
            not isinstance(values, Tensor)
            or values.ndim != X.ndim + 1
            or values.shape[:-3] != X.shape[:-2]
            or values.shape[-3] < 2
            or values.shape[-2:] != (X.shape[-2], self.num_outputs)
            or values.dtype != X.dtype
            or values.device != X.device
            or not torch.isfinite(values).all()
        ):
            raise ValueError("Expected finite aligned ensemble values (..., s, q, m).")
        if output_indices is not None:
            if not output_indices or any(
                type(i) is not int or not 0 <= i < self.num_outputs for i in output_indices
            ):
                raise ValueError("Invalid output indices.")
            values = values[..., output_indices]
        return make_ensemble_posterior(values)


    def physical_mean(self, X: Tensor, *, output: int = 0) -> Tensor:
        """Return scalar ensemble mean for PhysicsMean in physical coordinates."""
        return self.posterior(X, output_indices=[output]).mean.squeeze(-1)

    def physical_covariance(
        self, X1: Tensor, X2: Tensor, *, diag: bool = False, output: int = 0
    ) -> Tensor:
        """Return unbiased sample covariance for PhysicalCovarianceKernel.

        Member identities must be shared across inputs and calls. The resulting
        scalar kernel is PSD and retains cross-point dependence. This is a
        Gaussian moment approximation, not the empirical ensemble posterior.
        """
        a = self.posterior(X1, output_indices=[output]).values.squeeze(-1)
        b = self.posterior(X2, output_indices=[output]).values.squeeze(-1)
        if a.shape[-2] != b.shape[-2]:
            raise ValueError("Ensemble member counts must agree across inputs.")
        a = a - a.mean(dim=-2, keepdim=True)
        b = b - b.mean(dim=-2, keepdim=True)
        denominator = a.shape[-2] - 1
        if diag:
            if a.shape[-1] != b.shape[-1]:
                raise ValueError("Paired covariance requires equal point counts.")
            return (a * b).sum(dim=-2) / denominator
        return a.transpose(-1, -2) @ b / denominator
