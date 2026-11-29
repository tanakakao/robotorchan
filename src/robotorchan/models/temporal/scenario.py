"""Moment-matched BoTorch view of uncertain future input scenarios."""

import torch
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultitaskMultivariateNormal, MultivariateNormal
from linear_operator.operators import DenseLinearOperator
from torch import Tensor

from robotorchan.temporal.uncertain_prediction import scenario_predictive_moments


class ScenarioMomentGP(Model):
    """View a trained model under additive, joint input-error scenarios.

    Each offset has shape (d,) or (q,d), with the same scenario applied
    jointly to all candidates. The Gaussian posterior is moment matched;
    nonlinear acquisition values need not equal exact mixture integration.
    Offsets must preserve valid input coordinates, including categories.
    """

    def __init__(
        self,
        model: Model,
        offsets: Tensor,
        *,
        weights: Tensor | None = None,
        covariance_layout: str | None = None,
    ) -> None:
        super().__init__()
        if (
            offsets.ndim not in (2, 3)
            or not offsets.shape[0]
            or not offsets.is_floating_point()
            or not torch.isfinite(offsets).all()
        ):
            raise ValueError("offsets must be finite (s,d) or (s,q,d)")
        self.model = model
        self.register_buffer("offsets", offsets.detach().clone())
        self.register_buffer("weights", None if weights is None else weights.detach().clone())
        self.covariance_layout = covariance_layout

    @property
    def num_outputs(self) -> int:
        return self.model.num_outputs

    @property
    def batch_shape(self) -> torch.Size:
        return self.model.batch_shape

    def posterior(
        self,
        X: Tensor,
        output_indices: list[int] | None = None,
        observation_noise: bool | Tensor = False,
        posterior_transform=None,
        **kwargs,
    ) -> GPyTorchPosterior:
        if observation_noise is not False:
            raise ValueError("scenario moment view supports latent predictions only")
        if X.shape[-1] != self.offsets.shape[-1]:
            raise ValueError("offsets and X must share input width")
        if self.offsets.ndim == 3 and self.offsets.shape[-2] != X.shape[-2]:
            raise ValueError("candidate-specific offsets require matching q")
        if X.dtype != self.offsets.dtype or X.device != self.offsets.device:
            raise ValueError("offsets and X must share dtype/device")
        scenarios = torch.stack([X + offset for offset in self.offsets])
        mean, cov = scenario_predictive_moments(
            self.model,
            scenarios,
            weights=self.weights,
            covariance_layout=self.covariance_layout,
        )
        q, m = mean.shape[-2:]
        ids = list(range(m)) if output_indices is None else output_indices
        if not ids or len(set(ids)) != len(ids) or any(i < 0 or i >= m for i in ids):
            raise ValueError("invalid output indices")
        indices = torch.arange(q, device=X.device)[:, None] * m + X.new_tensor(ids).long()
        indices = indices.flatten()
        cov = cov[..., indices, :][..., :, indices]
        mean = mean[..., ids]
        if len(ids) == 1:
            distribution = MultivariateNormal(mean.squeeze(-1), DenseLinearOperator(cov))
        else:
            distribution = MultitaskMultivariateNormal(
                mean, DenseLinearOperator(cov), interleaved=True
            )
        posterior = GPyTorchPosterior(distribution)
        if posterior_transform is not None:
            return posterior_transform(posterior=posterior, X=X)
        return posterior
