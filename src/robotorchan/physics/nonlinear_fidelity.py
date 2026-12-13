"""Sequential nonlinear fidelity transfer with explicit predictive path sampling."""

from collections.abc import Callable, Sequence

import torch
from botorch.models.model import Model
from botorch.posteriors.ensemble import EnsemblePosterior
from linear_operator.utils.cholesky import psd_safe_cholesky
from torch import Tensor, nn

from robotorchan.models.non_gp.posterior import make_ensemble_posterior


class NonlinearFidelityPredictor(nn.Module):
    """Compose fitted scalar GPs in an ordered nonlinear fidelity hierarchy.

    The first model takes design inputs x; each later model takes (x, z),
    where z is the previous fidelity response. Independent fitted stages
    are assumed. Joint latent draws propagate uncertainty over all query
    points, instead of substituting a lower-fidelity posterior mean.

    This is a prediction composition, not a Gaussian BoTorch Model.
    Stage fitting, training feature construction and costs remain explicit.
    """

    def __init__(self, models: Sequence[Model]) -> None:
        super().__init__()
        if not models or any(model.num_outputs != 1 for model in models):
            raise ValueError("Require at least one single-output stage model.")
        self.models = nn.ModuleList(models)

    def sample_paths(
        self,
        X: Tensor,
        *,
        num_samples: int = 128,
        target_level: int | None = None,
        base_samples: Tensor | None = None,
    ) -> Tensor:
        """Return (num_samples, q, 1) joint latent draws at the target level.

        X is an unbatched design matrix (q, d). Optional standard-normal
        base samples have shape (levels, num_samples, q); they support
        reproducible path comparisons and common random numbers.
        Each stage must expose a scalar joint Gaussian posterior.
        """
        level = len(self.models) - 1 if target_level is None else target_level
        if type(level) is not int or not 0 <= level < len(self.models):
            raise ValueError("Target level is outside the fidelity hierarchy.")
        if X.ndim != 2 or min(X.shape) < 1 or not X.is_floating_point():
            raise ValueError("Expected a nonempty floating design matrix.")
        if not torch.isfinite(X).all() or type(num_samples) is not int or num_samples < 1:
            raise ValueError("Require finite inputs and positive sample count.")
        shape = (level + 1, num_samples, X.shape[0])
        if base_samples is None:
            base_samples = torch.randn(shape, dtype=X.dtype, device=X.device)
        elif (
            base_samples.shape != shape
            or base_samples.dtype != X.dtype
            or base_samples.device != X.device
            or not torch.isfinite(base_samples).all()
        ):
            raise ValueError("Base samples must match level, sample, and point dimensions.")

        def draw(model, inputs, noise):
            posterior = model.posterior(inputs)
            mean = posterior.mean.squeeze(-1)
            covariance = posterior.mvn.covariance_matrix
            return _draw_gaussian(mean, covariance, noise)

        paths = draw(self.models[0], X, base_samples[0])
        design = X.expand(num_samples, -1, -1)
        for i in range(1, level + 1):
            augmented = torch.cat((design, paths.unsqueeze(-1)), dim=-1)
            paths = draw(self.models[i], augmented, base_samples[i])
        return paths.unsqueeze(-1)


def _draw_gaussian(mean: Tensor, covariance: Tensor, noise: Tensor) -> Tensor:
    # Joint Cholesky sampling; use the existing numerical safeguard.
    factor = psd_safe_cholesky(covariance)
    return mean + (factor @ noise.unsqueeze(-1)).squeeze(-1)


def nonlinear_fidelity_training_inputs(
    X: Tensor, lower_response: Callable[[Tensor], Tensor]
) -> Tensor:
    """Augment design rows with explicitly supplied lower-fidelity responses.

    The callback can evaluate an available simulator or return aligned
    observations. A plug-in posterior mean is also possible but ignores
    training-input uncertainty. The caller controls data availability.
    """
    if X.ndim != 2 or min(X.shape) < 1 or not X.is_floating_point():
        raise ValueError("Expected a nonempty floating design matrix.")
    response = lower_response(X)
    if (
        response.shape != (*X.shape[:-1], 1)
        or response.dtype != X.dtype
        or response.device != X.device
        or not torch.isfinite(response).all()
        or not torch.isfinite(X).all()
    ):
        raise ValueError("Lower response must be finite and aligned with design rows.")
    return torch.cat((X, response), dim=-1)


class NonlinearFidelityModel(Model):
    """Target-level empirical posterior of a fitted nonlinear fidelity hierarchy.

    Fixed common random numbers make the empirical posterior deterministic
    during acquisition optimization. This adapter supports sample-based BO,
    not Gaussian analytic acquisitions or fantasy conditioning. Inputs
    contain design coordinates only; the target level is fixed.
    """

    def __init__(
        self,
        predictor: NonlinearFidelityPredictor,
        *,
        num_samples: int = 128,
        target_level: int | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        level = len(predictor.models) - 1 if target_level is None else target_level
        if type(level) is not int or not 0 <= level < len(predictor.models):
            raise ValueError("Target level is outside the fidelity hierarchy.")
        if type(num_samples) is not int or num_samples < 2:
            raise ValueError("Require at least two predictive samples.")
        self.predictor = predictor
        self.num_samples = num_samples
        self.target_level = level
        self.seed = seed

    @property
    def num_outputs(self) -> int:
        return 1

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
        if output_indices is not None and output_indices != [0]:
            raise ValueError("Only scalar output zero is supported.")
        if observation_noise is not False or posterior_transform is not None:
            raise NotImplementedError("Only untransformed latent predictions are supported.")
        if X.ndim < 2 or X.numel() == 0:
            raise ValueError("Expected nonempty design inputs (..., q, d).")
        generator = torch.Generator(device=X.device).manual_seed(self.seed)
        noise = torch.randn(
            self.target_level + 1,
            self.num_samples,
            X.shape[-2],
            generator=generator,
            dtype=X.dtype,
            device=X.device,
        )
        values = [
            self.predictor.sample_paths(
                points,
                num_samples=self.num_samples,
                target_level=self.target_level,
                base_samples=noise,
            )
            for points in X.reshape(-1, *X.shape[-2:])
        ]
        samples = torch.stack(values).reshape(
            *X.shape[:-2], self.num_samples, X.shape[-2], 1
        )
        return make_ensemble_posterior(samples)
