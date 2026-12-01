"""One-step information value for future decisions on a finite reference set."""

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models.model import Model
from botorch.utils.transforms import t_batch_mode_transform
from torch import Tensor


class DynamicKnowledgeGradient(AcquisitionFunction):
    """Monte Carlo one-step KG for a scalar Gaussian posterior.

    Evaluate a batch now and measure the expected improvement in the best
    posterior mean at a later decision time. The reference set is fixed.
    Observation variance is explicit in raw outcome units. This is a
    finite-design approximation, not a multistep control policy.
    """

    def __init__(
        self,
        model: Model,
        reference_X: Tensor,
        *,
        observation_variance: float,
        num_fantasies: int = 128,
        maximize: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__(model=model)
        if (
            model.num_outputs != 1
            or reference_X.ndim != 2
            or not len(reference_X)
            or not reference_X.is_floating_point()
            or not torch.isfinite(reference_X).all()
        ):
            raise ValueError("Expected scalar model and finite reference designs")
        noise = reference_X.new_tensor(observation_variance)
        if noise.ndim != 0 or not torch.isfinite(noise) or noise <= 0:
            raise ValueError("Observation variance must be positive and finite")
        if type(num_fantasies) is not int or num_fantasies < 2:
            raise ValueError("At least two fantasies are required")
        self.maximize = maximize
        self.num_fantasies = num_fantasies
        self.seed = seed
        self.register_buffer("reference_X", reference_X.detach().clone())
        self.register_buffer("noise", noise)

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        q = X.shape[-2]
        if X.shape[-1] != self.reference_X.shape[-1]:
            raise ValueError("Candidate and reference dimensions must match")
        reference = self.reference_X.to(X).expand(*X.shape[:-2], -1, -1)
        posterior = self.model.posterior(torch.cat((X, reference), dim=-2))
        mean = posterior.mean.squeeze(-1)
        covariance = posterior.mvn.covariance_matrix
        eye = torch.eye(q, dtype=X.dtype, device=X.device)
        observed_cov = covariance[..., :q, :q] + self.noise.to(X) * eye
        chol = torch.linalg.cholesky(observed_cov)
        cross = covariance[..., :q, q:]
        gain = torch.linalg.solve_triangular(chol, cross, upper=False)
        generator = torch.Generator(device=X.device).manual_seed(self.seed)
        normals = torch.randn(
            self.num_fantasies, q, generator=generator, dtype=X.dtype, device=X.device
        )
        # Antithetic samples make the expected posterior-mean shift zero.
        normals = torch.cat((normals, -normals), dim=0)
        future = mean[..., q:]
        fantasies = future.unsqueeze(-2) + normals @ gain
        if not self.maximize:
            future, fantasies = -future, -fantasies
        return fantasies.max(dim=-1).values.mean(dim=-1) - future.max(dim=-1).values
