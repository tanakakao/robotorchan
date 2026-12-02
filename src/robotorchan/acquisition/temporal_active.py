"""Gaussian information gain about a specified temporal prediction domain."""

import math

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models.model import Model
from botorch.utils.transforms import t_batch_mode_transform
from torch import Tensor


class TemporalIntegratedVarianceReduction(AcquisitionFunction):
    """Expected reduction of latent marginal variance over a reference grid.

    Reference rows may span future times and contexts. Candidate rows represent
    noisy scalar Gaussian observations. Joint q conditioning accounts for
    redundancy; the reference weights define the prediction domain.
    """

    def __init__(
        self,
        model: Model,
        reference_X: Tensor,
        *,
        observation_variance: float,
        weights: Tensor | None = None,
    ) -> None:
        super().__init__(model=model)
        if (
            model.num_outputs != 1
            or reference_X.ndim != 2
            or not len(reference_X)
            or not reference_X.is_floating_point()
            or not torch.isfinite(reference_X).all()
            or not math.isfinite(observation_variance)
            or observation_variance <= 0
        ):
            raise ValueError("Expected scalar Gaussian model, finite reference and positive noise")
        if weights is None:
            weights = reference_X.new_ones(len(reference_X))
        if (
            weights.shape != (len(reference_X),)
            or weights.dtype != reference_X.dtype
            or weights.device != reference_X.device
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
            or not (weights > 0).any()
        ):
            raise ValueError("Expected aligned nonnegative reference weights with positive mass")
        weights = weights / weights.max()
        self.register_buffer("reference_X", reference_X.detach().clone())
        self.register_buffer("weights", (weights / weights.sum()).detach().clone())
        self.register_buffer("noise", reference_X.new_tensor(observation_variance))

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        if X_pending is not None and X_pending.numel():
            raise NotImplementedError("Use a pending-conditioned temporal acquisition instead.")
        super().set_X_pending(None)

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        if X.shape[-1] != self.reference_X.shape[-1]:
            raise ValueError("Candidate and reference dimensions must agree")
        q = X.shape[-2]
        reference = self.reference_X.to(X).expand(*X.shape[:-2], -1, -1)
        posterior = self.model.posterior(torch.cat((X, reference), dim=-2))
        covariance = posterior.mvn.covariance_matrix
        observed = covariance[..., :q, :q]
        eye = torch.eye(q, dtype=X.dtype, device=X.device)
        factor = torch.linalg.cholesky(observed + self.noise.to(X) * eye)
        cross = covariance[..., :q, q:]
        solved = torch.linalg.solve_triangular(factor, cross, upper=False)
        reduction = solved.square().sum(dim=-2)
        return (reduction * self.weights.to(X)).sum(dim=-1)


class TemporalInformationGain(TemporalIntegratedVarianceReduction):
    """Mutual information between noisy candidate observations and latent reference.

    Reference jitter defines a regularized reference random vector, allowing
    duplicate reference rows. This is joint Gaussian MI, not marginal entropy.
    """

    def __init__(
        self,
        model: Model,
        reference_X: Tensor,
        *,
        observation_variance: float,
        reference_jitter: float = 1e-6,
    ) -> None:
        super().__init__(model, reference_X, observation_variance=observation_variance)
        if not math.isfinite(reference_jitter) or reference_jitter <= 0:
            raise ValueError("Reference jitter must be positive and finite")
        self.register_buffer("reference_jitter", reference_X.new_tensor(reference_jitter))

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        if X.shape[-1] != self.reference_X.shape[-1]:
            raise ValueError("Candidate and reference dimensions must agree")
        q = X.shape[-2]
        reference = self.reference_X.to(X).expand(*X.shape[:-2], -1, -1)
        cov = self.model.posterior(torch.cat((X, reference), dim=-2)).mvn.covariance_matrix
        eye = torch.eye(q, dtype=X.dtype, device=X.device)
        ref_eye = torch.eye(reference.shape[-2], dtype=X.dtype, device=X.device)
        observed = cov[..., :q, :q] + self.noise.to(X) * eye
        ref_cov = cov[..., q:, q:] + self.reference_jitter.to(X) * ref_eye
        factor = torch.linalg.cholesky(ref_cov)
        solved = torch.linalg.solve_triangular(factor, cov[..., q:, :q], upper=False)
        conditional = observed - solved.transpose(-1, -2) @ solved
        before = torch.linalg.cholesky(observed)
        after = torch.linalg.cholesky(conditional)
        return (
            before.diagonal(dim1=-2, dim2=-1).log().sum(-1)
            - after.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        ).clamp_min(0)


class TemporalUncertainty(AcquisitionFunction):
    """Joint noisy observation information about the candidate latent values."""

    def __init__(self, model: Model, *, observation_variance: float) -> None:
        super().__init__(model=model)
        if (
            model.num_outputs != 1
            or not math.isfinite(observation_variance)
            or observation_variance <= 0
        ):
            raise ValueError("Expected scalar model and positive finite noise")
        self.observation_variance = observation_variance

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        covariance = self.model.posterior(X).mvn.covariance_matrix
        eye = torch.eye(X.shape[-2], dtype=X.dtype, device=X.device)
        factor = torch.linalg.cholesky(eye + covariance / self.observation_variance)
        return factor.diagonal(dim1=-2, dim2=-1).log().sum(-1)


class TemporalLevelSetReduction(TemporalIntegratedVarianceReduction):
    """Boundary-weighted variance reduction using current reference posterior.

    Weights are proportional to p(1-p), where p is the posterior probability
    of exceeding the threshold. This is a local proxy, not exact expected
    reduction of classification error or excursion-set entropy.
    """

    def __init__(
        self,
        model: Model,
        reference_X: Tensor,
        *,
        threshold: float,
        observation_variance: float,
        weights: Tensor | None = None,
    ) -> None:
        if not math.isfinite(threshold):
            raise ValueError("Threshold must be finite")
        super().__init__(
            model, reference_X, observation_variance=observation_variance, weights=weights
        )
        with torch.no_grad():
            posterior = model.posterior(reference_X)
            mean = posterior.mean.squeeze(-1)
            sd = posterior.variance.squeeze(-1).clamp_min(torch.finfo(mean.dtype).tiny).sqrt()
            z = (mean - threshold) / sd
            # log Phi(z) + log Phi(-z) avoids cancellation in either tail.
            log_weight = torch.special.log_ndtr(z) + torch.special.log_ndtr(-z)
            log_weight = log_weight + self.weights.log()
            if not torch.isfinite(log_weight).any():
                raise ValueError("No numerically resolvable boundary in reference domain")
            self.weights.copy_(torch.softmax(log_weight, dim=-1))


class TemporalConditionalVarianceReduction(TemporalIntegratedVarianceReduction):
    """Additional reference variance reduction conditional on pending observations."""

    def __init__(
        self,
        model: Model,
        reference_X: Tensor,
        *,
        observation_variance: float,
        weights: Tensor | None = None,
        X_pending: Tensor | None = None,
    ) -> None:
        super().__init__(
            model, reference_X, observation_variance=observation_variance, weights=weights
        )
        self.register_buffer("X_pending", None)
        self.set_X_pending(X_pending)

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        if X_pending is not None:
            if (
                X_pending.ndim != 2
                or X_pending.shape[-1] != self.reference_X.shape[-1]
                or not torch.isfinite(X_pending).all()
            ):
                raise ValueError("Expected finite pending rows aligned with reference")
            X_pending = X_pending.detach().clone()
        self.X_pending = X_pending

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        if self.X_pending is None or not len(self.X_pending):
            return super().forward(X)
        pending = self.X_pending.to(X).expand(*X.shape[:-2], -1, -1)
        joint = torch.cat((pending, X), dim=-2)
        return (super().forward(joint) - super().forward(pending)).clamp_min(0)


class TemporalConditionalInformationGain(TemporalInformationGain):
    """Joint Gaussian reference information conditional on pending noisy observations."""

    def __init__(
        self,
        model: Model,
        reference_X: Tensor,
        *,
        observation_variance: float,
        reference_jitter: float = 1e-6,
        X_pending: Tensor | None = None,
    ) -> None:
        super().__init__(
            model,
            reference_X,
            observation_variance=observation_variance,
            reference_jitter=reference_jitter,
        )
        self.register_buffer("X_pending", None)
        self.set_X_pending(X_pending)

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        if X_pending is not None:
            if (
                X_pending.ndim != 2
                or X_pending.shape[-1] != self.reference_X.shape[-1]
                or not torch.isfinite(X_pending).all()
            ):
                raise ValueError("Expected finite pending rows aligned with reference")
            X_pending = X_pending.detach().clone()
        self.X_pending = X_pending

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        if self.X_pending is None or not len(self.X_pending):
            return super().forward(X)
        pending = self.X_pending.to(X).expand(*X.shape[:-2], -1, -1)
        joint = torch.cat((pending, X), dim=-2)
        return (super().forward(joint) - super().forward(pending)).clamp_min(0)


class TemporalConditionalLevelSetReduction(TemporalConditionalVarianceReduction):
    """Pending-conditioned variance reduction with fixed current boundary weights.

    The boundary weights are computed before pending outcomes arrive. This is
    not an expectation over future boundary locations.
    """

    def __init__(
        self,
        model: Model,
        reference_X: Tensor,
        *,
        threshold: float,
        observation_variance: float,
        weights: Tensor | None = None,
        X_pending: Tensor | None = None,
    ) -> None:
        boundary = TemporalLevelSetReduction(
            model,
            reference_X,
            threshold=threshold,
            observation_variance=observation_variance,
            weights=weights,
        )
        super().__init__(
            model,
            reference_X,
            observation_variance=observation_variance,
            weights=boundary.weights,
            X_pending=X_pending,
        )
