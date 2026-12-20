"""General likelihood Bayesian experimental design with fixed Monte Carlo draws."""

import math
from collections.abc import Callable

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.utils.transforms import concatenate_pending_points
from torch import Tensor
from torch.distributions import Distribution


class qBayesianInformationGain(AcquisitionFunction):
    """Estimate joint parameter EIG using nested MC or prior contrastive estimation.

    distribution_function(X, theta) must return a distribution with batch shape
    (*X.shape[:-2], len(theta)) and an event shape covering all joint observations.
    theta has shape (n, p). sample_function(distribution, base_samples) must
    return one observation per batch member, using fixed external randomness.
    The base samples have one leading row per outer parameter draw; their other
    dimensions are application-defined. Discrete samplers are not pathwise
    differentiable: use derivative-free optimization for these likelihoods.

    Supply independent outer and contrast samples from the current parameter
    posterior. PCE includes the generating draw in its evidence estimate;
    its lower-bound property holds in expectation for iid samples, not for
    each realized estimate. Pending points are included as joint observations.
    """

    def __init__(
        self,
        distribution_function: Callable[[Tensor, Tensor], Distribution],
        sample_function: Callable[[Distribution, Tensor], Tensor],
        outer_samples: Tensor,
        contrast_samples: Tensor,
        base_samples: Tensor,
        *,
        estimator: str = "nmc",
        X_pending: Tensor | None = None,
    ) -> None:
        super().__init__(model=None)
        if estimator not in ("nmc", "pce"):
            raise ValueError("Expected estimator nmc or pce.")
        if (
            outer_samples.ndim != 2
            or contrast_samples.ndim != 2
            or not outer_samples.numel()
            or not contrast_samples.numel()
            or outer_samples.shape[-1] != contrast_samples.shape[-1]
            or base_samples.ndim < 1
            or not base_samples.numel()
            or base_samples.shape[0] != outer_samples.shape[0]
        ):
            raise ValueError("Invalid outer, contrast or base sample dimensions.")
        for value in (outer_samples, contrast_samples, base_samples):
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError("Samples must be finite floating-point tensors.")
        self.distribution_function = distribution_function
        self.sample_function = sample_function
        self.estimator = estimator
        self.register_buffer("outer_samples", outer_samples.detach().clone())
        self.register_buffer("contrast_samples", contrast_samples.detach().clone())
        self.register_buffer("base_samples", base_samples.detach().clone())
        self.set_X_pending(X_pending)

    @concatenate_pending_points
    def forward(self, X: Tensor) -> Tensor:
        """Return information in nats for each design batch (..., q, d)."""
        theta = self.outer_samples.to(X)
        y, conditional = _joint_observations(
            X, theta, self.base_samples.to(X), self.distribution_function, self.sample_function
        )
        contrast = self.distribution_function(X, self.contrast_samples.to(X))
        batch = X.shape[:-2]
        n = theta.shape[0]
        m = self.contrast_samples.shape[0]
        if contrast.batch_shape != (*batch, m) or contrast.event_shape != y.shape[len(batch) + 1 :]:
            raise ValueError("Distributions must have design and parameter batch axes.")
        # Move the generating draw to a leading sample axis, then broadcast
        # over all contrast parameters. Keep the event axes intact.
        crossed = y.movedim(len(batch), 0).unsqueeze(1 + len(batch))
        log_density = contrast.log_prob(crossed)
        if conditional.shape != (*batch, n) or log_density.shape != (n, *batch, m):
            raise ValueError("Likelihood must reduce all joint observation event axes.")
        if torch.isnan(log_density).any() or torch.isposinf(log_density).any():
            raise ValueError("Invalid contrast log likelihood.")
        conditional = conditional.movedim(-1, 0)
        if self.estimator == "pce":
            log_density = torch.cat((log_density, conditional.unsqueeze(-1)), dim=-1)
            m += 1
        evidence = torch.logsumexp(log_density, dim=-1) - math.log(m)
        if not torch.isfinite(evidence).all():
            raise ValueError("Estimated evidence is zero; increase contrasts or use PCE.")
        return (conditional - evidence).mean(dim=0)


def _joint_observations(
    X: Tensor,
    theta: Tensor,
    base: Tensor,
    distribution_function: Callable[[Tensor, Tensor], Distribution],
    sample_function: Callable[[Distribution, Tensor], Tensor],
) -> tuple[Tensor, Tensor]:
    """Generate one joint observation per outer draw and evaluate its likelihood."""
    dist = distribution_function(X, theta)
    batch = (*X.shape[:-2], theta.shape[0])
    if dist.batch_shape != batch:
        raise ValueError("Distributions must have design and parameter batch axes.")
    y = sample_function(dist, base)
    if y.shape != (*dist.batch_shape, *dist.event_shape):
        raise ValueError("Sampler must return one joint observation per outer batch member.")
    if not torch.isfinite(y).all():
        raise ValueError("Sampler returned nonfinite observations.")
    logp = dist.log_prob(y)
    if logp.shape != batch or not torch.isfinite(logp).all():
        raise ValueError("Generating conditional log likelihood must be finite and scalar.")
    return y, logp


class qVariationalBayesianInformationGain(AcquisitionFunction):
    """Posterior variational bound, VNMC or ACE with a normalized proposal.

    The observation distribution and sampler follow qBayesianInformationGain.
    prior is a normalized Distribution with event shape (p,) and no batch.
    proposal_function(X, y) returns a normalized parameter distribution with
    batch shape (..., n_outer) and event shape (p,).
    For VNMC/ACE, proposal_sample_function(proposal, base) returns draws with
    shape (m, ..., n_outer, p); proposal_base_samples starts with (m, n_outer).
    paired_log_likelihood(X, theta, y) evaluates each paired parameter/outcome
    and returns shape (..., n_outer) or (m, ..., n_outer). X is broadcastable
    across the leading sample axis, and y across the contrast axis.

    Outer samples must be iid from prior, and proposal draws conditionally iid.
    The proposal must cover the posterior for VNMC/ACE. Fixed samples support
    deterministic design optimization but realized estimates are not bounds.
    Train proposals externally, e.g. by maximizing the variational objective
    on independent simulated parameter/observation pairs. No automatic fitting.
    """

    def __init__(
        self,
        distribution_function: Callable[[Tensor, Tensor], Distribution],
        sample_function: Callable[[Distribution, Tensor], Tensor],
        outer_samples: Tensor,
        base_samples: Tensor,
        prior: Distribution,
        proposal_function: Callable[[Tensor, Tensor], Distribution],
        *,
        estimator: str = "variational",
        proposal_sample_function: Callable[[Distribution, Tensor], Tensor] | None = None,
        proposal_base_samples: Tensor | None = None,
        paired_log_likelihood: Callable[[Tensor, Tensor, Tensor], Tensor] | None = None,
        X_pending: Tensor | None = None,
    ) -> None:
        super().__init__(model=None)
        if estimator not in ("variational", "vnmc", "ace"):
            raise ValueError("Expected estimator variational, vnmc or ace.")
        if outer_samples.ndim != 2 or not outer_samples.numel():
            raise ValueError("Expected outer samples (n, p).")
        if base_samples.ndim < 1 or base_samples.shape[0] != outer_samples.shape[0]:
            raise ValueError("Expected one base sample per outer draw.")
        if prior.batch_shape or prior.event_shape != (outer_samples.shape[-1],):
            raise ValueError("Prior must have no batch and event shape (p,).")
        if estimator != "variational":
            if (
                proposal_sample_function is None
                or paired_log_likelihood is None
                or proposal_base_samples is None
                or proposal_base_samples.ndim < 2
                or proposal_base_samples.shape[0] < 1
                or proposal_base_samples.shape[1] != outer_samples.shape[0]
            ):
                raise ValueError("VNMC/ACE require paired likelihood and proposal base draws.")
        for value in (outer_samples, base_samples, proposal_base_samples):
            if value is not None and (
                not value.numel()
                or not value.is_floating_point()
                or not torch.isfinite(value).all()
            ):
                raise ValueError("Samples must be finite floating-point tensors.")
        self.distribution_function = distribution_function
        self.sample_function = sample_function
        self.prior = prior
        self.proposal_function = proposal_function
        self.estimator = estimator
        self.proposal_sample_function = proposal_sample_function
        self.paired_log_likelihood = paired_log_likelihood
        self.register_buffer("outer_samples", outer_samples.detach().clone())
        self.register_buffer("base_samples", base_samples.detach().clone())
        self.register_buffer(
            "proposal_base_samples",
            None if proposal_base_samples is None else proposal_base_samples.detach().clone(),
        )
        self.set_X_pending(X_pending)

    @concatenate_pending_points
    def forward(self, X: Tensor) -> Tensor:
        """Evaluate the selected estimator in nats."""
        theta = self.outer_samples.to(X)
        y, conditional = _joint_observations(
            X, theta, self.base_samples.to(X), self.distribution_function, self.sample_function
        )
        proposal = self.proposal_function(X, y)
        if proposal.batch_shape != conditional.shape or proposal.event_shape != theta.shape[-1:]:
            raise ValueError("Proposal must have design/outer batch axes and event shape (p,).")
        log_prior = self.prior.log_prob(theta)
        log_proposal = proposal.log_prob(theta)
        if not torch.isfinite(log_prior).all() or not torch.isfinite(log_proposal).all():
            raise ValueError("Outer parameter log densities must be finite.")
        if self.estimator == "variational":
            return (log_proposal - log_prior).mean(dim=-1)

        samples = self.proposal_sample_function(proposal, self.proposal_base_samples.to(X))
        m = self.proposal_base_samples.shape[0]
        if samples.shape != (m, *conditional.shape, theta.shape[-1]):
            raise ValueError("Proposal sampler returned an invalid shape.")
        if not torch.isfinite(samples).all():
            raise ValueError("Proposal samples must be finite.")
        paired = self.paired_log_likelihood(X, samples, y.unsqueeze(0))
        if paired.shape != (m, *conditional.shape):
            raise ValueError("Paired log likelihood must have contrast and outer batch axes.")
        proposal_density = proposal.log_prob(samples)
        if not torch.isfinite(proposal_density).all():
            raise ValueError("Proposal draw log densities must be finite.")
        log_weights = paired + self.prior.log_prob(samples) - proposal_density
        if torch.isnan(log_weights).any() or torch.isposinf(log_weights).any():
            raise ValueError("Invalid importance weights.")
        if self.estimator == "ace":
            generating = conditional + log_prior - log_proposal
            log_weights = torch.cat((log_weights, generating.unsqueeze(0)), dim=0)
            m += 1
        evidence = torch.logsumexp(log_weights, dim=0) - math.log(m)
        if not torch.isfinite(evidence).all():
            raise ValueError("Estimated evidence is zero; increase contrasts or use ACE.")
        return (conditional - evidence).mean(dim=-1)
