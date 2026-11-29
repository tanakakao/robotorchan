"""Expose a scalar long-format GP as a joint multi-output BoTorch model."""

import torch
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultitaskMultivariateNormal
from torch import Tensor


class LongFormatMultiOutputGP(Model):
    """View an existing scalar GP with final task column as multi-output.

    The underlying model owns training, covariance and outcome transforms.
    Candidate inputs omit the task column; task IDs are inserted as fixed
    discrete coordinates. Joint covariance is preserved in point-major
    order. Supports scalar Gaussian GPyTorchPosterior models only.
    """

    def __init__(self, model: Model, task_ids: Tensor) -> None:
        super().__init__()
        if model.num_outputs != 1 or model.batch_shape != torch.Size():
            raise ValueError("an unbatched scalar-output GP is required")
        if (
            task_ids.ndim != 1
            or not task_ids.numel()
            or not task_ids.is_floating_point()
            or not torch.isfinite(task_ids).all()
            or (task_ids < 0).any()
            or (task_ids != task_ids.round()).any()
            or task_ids.unique().numel() != task_ids.numel()
        ):
            raise ValueError("task IDs must be unique nonnegative integer-valued floats")
        self.model = model
        self.register_buffer("task_ids", task_ids.detach().clone())

    @property
    def num_outputs(self) -> int:
        return self.task_ids.numel()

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
        """Return a native interleaved multitask Gaussian posterior."""
        if X.ndim < 2 or not X.shape[-2] or not X.shape[-1]:
            raise ValueError("X must have shape (..., q, d)")
        ids = self.task_ids
        if output_indices is not None:
            if not output_indices or len(set(output_indices)) != len(output_indices):
                raise ValueError("output indices must be unique and nonempty")
            if any(i < 0 or i >= self.num_outputs for i in output_indices):
                raise ValueError("output index out of range")
            ids = ids[output_indices]
        q, d = X.shape[-2:]
        m = len(ids)
        prefix = X.shape[:-2]
        expanded = X.unsqueeze(-2).expand(*prefix, q, m, d)
        tasks = ids.to(X).reshape(*([1] * len(prefix)), 1, m, 1)
        long_X = torch.cat((expanded, tasks.expand(*prefix, q, m, 1)), dim=-1)
        long_X = long_X.reshape(*prefix, q * m, d + 1)
        noise = observation_noise
        if isinstance(noise, Tensor):
            noise = torch.broadcast_to(noise, (*prefix, q, m)).reshape(*prefix, q * m, 1)
        p = self.model.posterior(long_X, observation_noise=noise, **kwargs)
        if not isinstance(p, GPyTorchPosterior):
            raise TypeError("the underlying GP must return a Gaussian GPyTorchPosterior")
        distribution = MultitaskMultivariateNormal(
            p.mean.reshape(*prefix, q, m),
            p.distribution.lazy_covariance_matrix,
            interleaved=True,
        )
        posterior = GPyTorchPosterior(distribution)
        if posterior_transform is not None:
            return posterior_transform(posterior=posterior, X=X)
        return posterior
