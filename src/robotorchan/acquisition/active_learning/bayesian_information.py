"""General likelihood Bayesian experimental design with fixed Monte Carlo draws."""

import math
from collections.abc import Callable, Iterator, Sequence

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.utils.transforms import concatenate_pending_points
from torch import Tensor
from torch.distributions import Distribution

from robotorchan.objectives.risk import RiskMeasure, WorstCase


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
        if estimator != "variational" and (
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


class _FinitePosteriorDesign(AcquisitionFunction):
    """Shared finite-posterior observation integration for Bayesian design."""

    def __init__(
        self,
        distribution_function: Callable[[Tensor, Tensor], Distribution],
        sample_function: Callable[[Distribution, Tensor], Tensor],
        particles: Tensor,
        base_samples: Tensor,
        *,
        weights: Tensor | None,
        X_pending: Tensor | None,
    ) -> None:
        super().__init__(model=None)
        if (
            particles.ndim != 2
            or not particles.numel()
            or not particles.is_floating_point()
            or not torch.isfinite(particles).all()
        ):
            raise ValueError("Expected finite floating-point particles (h, p).")
        h = particles.shape[0]
        if (
            base_samples.ndim < 2
            or base_samples.shape[1] != h
            or not base_samples.numel()
            or not base_samples.is_floating_point()
            or not torch.isfinite(base_samples).all()
        ):
            raise ValueError("Expected finite base samples (s, h, ...).")
        if weights is None:
            weights = particles.new_ones(h)
        if (
            weights.shape != (h,)
            or not weights.is_floating_point()
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
            or not (weights > 0).any()
        ):
            raise ValueError("Expected finite nonnegative weights with positive total mass.")
        active = weights.to(device=particles.device) > 0
        weights = weights.to(device=particles.device)[active]
        log_weights = torch.log_softmax(weights.log(), dim=0)
        self.distribution_function = distribution_function
        self.sample_function = sample_function
        self.register_buffer("particles", particles[active].detach().clone())
        self.register_buffer(
            "base_samples", base_samples.to(particles.device)[:, active].detach().clone()
        )
        self.register_buffer("log_weights", log_weights.detach().clone())
        self.set_X_pending(X_pending)
        self.register_buffer("_active_particles", active)

    def _joint_log_likelihoods(
        self, X: Tensor, base_samples: Tensor | None = None
    ) -> Iterator[Tensor]:
        """Yield likelihood matrices with generating and evaluated particle axes."""
        particles = self.particles.to(X)
        h = particles.shape[0]
        batch = X.shape[:-2]
        dist = self.distribution_function(X, particles)
        if dist.batch_shape != (*batch, h):
            raise ValueError("Distribution must have design and particle batch axes.")
        samples = self.base_samples if base_samples is None else base_samples
        for base in samples.to(X):
            y = self.sample_function(dist, base)
            if y.shape != (*dist.batch_shape, *dist.event_shape):
                raise ValueError("Sampler must return one joint observation per particle.")
            if not torch.isfinite(y).all():
                raise ValueError("Sampler returned nonfinite observations.")
            crossed = y.movedim(len(batch), 0).unsqueeze(len(batch) + 1)
            logp = dist.log_prob(crossed).movedim(0, -2)
            if logp.shape != (*batch, h, h):
                raise ValueError("Likelihood must reduce the observation event axes.")
            if (
                torch.isnan(logp).any()
                or torch.isposinf(logp).any()
                or not torch.isfinite(logp.diagonal(dim1=-2, dim2=-1)).all()
            ):
                raise ValueError("Invalid particle likelihood.")
            yield logp


class qGoalOrientedInformationGain(_FinitePosteriorDesign):
    """Finite-posterior design for nonlinear targets and model discrimination.

    The likelihood callback follows qBayesianInformationGain, with all active
    particles enumerated. The observation sampler returns (..., h, event...)
    from fixed base draws (h, ...). For multiple observation replicates, supply
    base_samples (s, h, ...); the sampler is called once per replicate.

    Groups (h,) specify a discrete target, such as model identity or a binned
    nonlinear quantity. Target values (h, k) specify a continuous/vector
    quantity for expected posterior squared-error reduction. Exactly one
    target type is required. Nuisance parameters are marginalized in the
    finite posterior rather than fixed at their means. Information is in nats;
    variance reduction is in squared target units, summed over components.
    """

    def __init__(
        self,
        distribution_function: Callable[[Tensor, Tensor], Distribution],
        sample_function: Callable[[Distribution, Tensor], Tensor],
        particles: Tensor,
        base_samples: Tensor,
        *,
        weights: Tensor | None = None,
        groups: Tensor | None = None,
        target_values: Tensor | None = None,
        X_pending: Tensor | None = None,
    ) -> None:
        super().__init__(
            distribution_function,
            sample_function,
            particles,
            base_samples,
            weights=weights,
            X_pending=X_pending,
        )
        h = particles.shape[0]
        if (groups is None) == (target_values is None):
            raise ValueError("Specify exactly one of groups or target_values.")
        if groups is not None and (
            groups.shape != (h,) or groups.dtype != torch.long or (groups < 0).any()
        ):
            raise ValueError("Expected nonnegative integer groups (h,).")
        if target_values is not None and (
            target_values.ndim != 2
            or target_values.shape[0] != h
            or not target_values.numel()
            or not target_values.is_floating_point()
            or not torch.isfinite(target_values).all()
        ):
            raise ValueError("Expected finite target values (h, k).")
        active = self._active_particles
        self.register_buffer(
            "groups", None if groups is None else groups.to(particles.device)[active].clone()
        )
        self.register_buffer(
            "target_values",
            None
            if target_values is None
            else target_values.to(particles.device)[active].detach().clone(),
        )

    @concatenate_pending_points
    def forward(self, X: Tensor) -> Tensor:
        """Evaluate expected target information or squared-error reduction."""
        h = self.particles.shape[0]
        log_weights = self.log_weights.to(X)
        weights = log_weights.exp()
        if self.groups is not None:
            groups = self.groups
            same = groups[:, None] == groups[None, :]
            grouped = log_weights.expand(h, h).masked_fill(~same, -torch.inf)
            grouped = grouped - torch.logsumexp(grouped, dim=-1, keepdim=True)
        else:
            targets = self.target_values.to(X)
            prior_mean = weights @ targets
        scores = []
        for logp in self._joint_log_likelihoods(X):
            joint = logp + log_weights
            evidence = torch.logsumexp(joint, dim=-1)
            if self.groups is not None:
                conditional = torch.logsumexp(logp + grouped, dim=-1)
                gain = conditional - evidence
            else:
                posterior_mean = (joint - evidence.unsqueeze(-1)).exp() @ targets
                gain = (posterior_mean - prior_mean).square().sum(dim=-1)
            scores.append((gain * weights).sum(dim=-1))
        return torch.stack(scores).mean(dim=0)


class qExpectedValueOfSampleInformation(_FinitePosteriorDesign):
    """Expected improvement in a finite terminal Bayesian decision problem.

    Supply exactly one of utilities or losses, each with shape (h, a):
    one row per posterior particle and one column per feasible terminal
    action. The acquisition maximizes expected utility improvement (or
    reduction in minimum expected loss), in the units of the decision table.

    The action set is fixed across particles and proposed designs. Joint
    observation samples use the same contract as goal-oriented information
    gain. The posterior decision is optimized separately for every simulated
    observation. Pending observations are included jointly, not subtracted.
    Finite Monte Carlo estimates can be negative; no clipping is applied.
    """

    def __init__(
        self,
        distribution_function: Callable[[Tensor, Tensor], Distribution],
        sample_function: Callable[[Distribution, Tensor], Tensor],
        particles: Tensor,
        base_samples: Tensor,
        *,
        utilities: Tensor | None = None,
        losses: Tensor | None = None,
        weights: Tensor | None = None,
        X_pending: Tensor | None = None,
    ) -> None:
        super().__init__(
            distribution_function,
            sample_function,
            particles,
            base_samples,
            weights=weights,
            X_pending=X_pending,
        )
        if (utilities is None) == (losses is None):
            raise ValueError("Specify exactly one of utilities or losses.")
        table = utilities if utilities is not None else -losses
        if (
            table.ndim != 2
            or table.shape[0] != particles.shape[0]
            or table.shape[1] < 1
            or not table.is_floating_point()
            or not torch.isfinite(table).all()
        ):
            raise ValueError("Expected finite decision table (h, a).")
        self.register_buffer(
            "utilities", table.to(particles.device)[self._active_particles].detach().clone()
        )

    def prior_expected_utilities(self) -> Tensor:
        """Expected utility for each action before the proposed observations."""
        return self.log_weights.exp().to(self.utilities) @ self.utilities

    def prior_optimal_action(self) -> Tensor:
        """Index of the current Bayes-optimal action (first index on ties)."""
        return self.prior_expected_utilities().argmax(dim=-1)

    def expected_value_of_perfect_information(self) -> Tensor:
        """EVPI for the supplied finite decision problem."""
        weights = self.log_weights.exp().to(self.utilities)
        perfect = weights @ self.utilities.amax(dim=-1)
        return perfect - self.prior_expected_utilities().amax(dim=-1)

    @concatenate_pending_points
    def forward(self, X: Tensor) -> Tensor:
        """Evaluate joint EVSI for each design batch."""
        log_weights = self.log_weights.to(X)
        weights = log_weights.exp()
        utilities = self.utilities.to(X)
        current = (weights @ utilities).amax(dim=-1)
        scores = []
        for logp in self._joint_log_likelihoods(X):
            posterior = torch.softmax(logp + log_weights, dim=-1)
            optimal = (posterior @ utilities).amax(dim=-1)
            scores.append(((optimal - current) * weights).sum(dim=-1))
        return torch.stack(scores).mean(dim=0)


class ExperimentalDesignCost(AcquisitionFunction):
    """Compose a linear-scale joint design acquisition with deterministic batch cost.

    cost(X) returns total cost of each candidate batch, with shape X.shape[:-2].
    It may include shared setup costs, selected sensors, fidelity or replicates.
    mode="rate" returns incremental utility per cost; mode="net" subtracts
    cost_weight times cost from incremental utility. Signed Monte Carlo
    scores are retained, not clipped. Rate is a heuristic, not budget optimality.

    Pending locations belong to this wrapper. If present, evaluate the base
    joint acquisition on X plus pending and subtract its score on pending
    alone. Only new candidates are charged. The base acquisition must support
    variable q and have no pending state of its own. The two evaluations are
    finite-sample estimates, not outcome-conditioned posterior updates.
    """

    def __init__(
        self,
        acquisition: AcquisitionFunction,
        cost: Callable[[Tensor], Tensor],
        *,
        mode: str = "rate",
        cost_weight: float = 1.0,
        X_pending: Tensor | None = None,
    ) -> None:
        super().__init__(model=acquisition.model)
        if mode not in ("rate", "net"):
            raise ValueError("Expected cost mode rate or net.")
        if not math.isfinite(cost_weight) or cost_weight < 0:
            raise ValueError("Cost weight must be finite and nonnegative.")
        if getattr(acquisition, "X_pending", None) is not None:
            raise ValueError("Set pending points on the cost wrapper, not the base acquisition.")
        self.acquisition = acquisition
        self.cost = cost
        self.mode = mode
        self.cost_weight = cost_weight
        self.set_X_pending(X_pending)

    def batch_cost(self, X: Tensor) -> Tensor:
        """Evaluate deterministic total cost for new experiments only."""
        cost = self.cost(X)
        if (
            cost.shape != X.shape[:-2]
            or cost.dtype != X.dtype
            or cost.device != X.device
            or not torch.isfinite(cost).all()
            or (cost <= 0).any()
        ):
            raise ValueError("Expected finite positive batch cost with matching shape and dtype.")
        return cost

    def budget_constraint(self, budget: float) -> Callable[[Tensor], Tensor]:
        """Return a nonnegative-feasible inter-point budget constraint callable."""
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("Budget must be finite and positive.")

        def remaining(X: Tensor) -> Tensor:
            return budget - self.batch_cost(X)

        return remaining

    def forward(self, X: Tensor) -> Tensor:
        """Evaluate new experiment utility relative to pending observations."""
        if getattr(self.acquisition, "X_pending", None) is not None:
            raise ValueError("Set pending points on the cost wrapper, not the base acquisition.")
        cost = self.batch_cost(X)
        if self.X_pending is None:
            utility = self.acquisition(X)
        else:
            pending = self.X_pending.to(X).expand(*X.shape[:-2], *self.X_pending.shape[-2:])
            joint = torch.cat((X, pending), dim=-2)
            utility = self.acquisition(joint) - self.acquisition(pending)
        if utility.shape != cost.shape or not torch.isfinite(utility).all():
            raise ValueError("Expected one finite linear-scale utility per design batch.")
        if self.mode == "net":
            return utility - self.cost_weight * cost
        return utility / cost


def update_hypothesis_log_weights(
    log_weights: Tensor, distribution: Distribution, observed: Tensor
) -> Tensor:
    """Update a finite posterior using a normalized joint observation likelihood.

    The distribution batch shape is (h,), and observed has its event shape.
    Use a likelihood conditional on all earlier observations. Zero prior
    probabilities remain zero; impossible observations raise an error.
    """
    if (
        log_weights.ndim != 1
        or not log_weights.numel()
        or not log_weights.is_floating_point()
        or torch.isnan(log_weights).any()
        or torch.isposinf(log_weights).any()
        or not torch.isfinite(log_weights).any()
        or distribution.batch_shape != log_weights.shape
        or observed.shape != distribution.event_shape
        or not torch.isfinite(observed).all()
    ):
        raise ValueError("Invalid prior weights or joint observation shape.")
    likelihood = distribution.log_prob(observed)
    if (
        likelihood.shape != log_weights.shape
        or likelihood.device != log_weights.device
        or likelihood.dtype != log_weights.dtype
        or torch.isnan(likelihood).any()
        or torch.isposinf(likelihood).any()
    ):
        raise ValueError("Invalid particle log likelihood.")
    active = log_weights.isfinite()
    possible = active & likelihood.isfinite()
    if not possible.any():
        raise ValueError("Observation has no finite predictive likelihood.")
    prior = log_weights - log_weights[active].amax()
    likelihood = likelihood.masked_fill(~active, -torch.inf)
    likelihood = likelihood - likelihood[possible].amax()
    updated = prior + likelihood
    if not torch.isfinite(updated).any():
        raise ValueError("Observation has no finite predictive likelihood.")
    return torch.log_softmax(updated, dim=-1)


class qTwoStageExpectedValueOfSampleInformation(qExpectedValueOfSampleInformation):
    """Two-stage adaptive decision design for conditionally independent experiments.

    First-stage X may be a joint batch. After each simulated first observation,
    select the best second-stage batch from followup_designs (k, q2, d), or
    stop if allow_stop=True. The second-stage utility is terminal EVSI minus
    followup_costs (k,), in utility units. First-stage cost is external.

    The second experiment is conditionally independent of the first given
    the particle. Both stages use the same observation callback with fixed
    stage-specific randomness (s2, h, ...). All finite particles are retained
    in the posterior calculation; no posterior resampling is performed.
    Finite nested MC and maximization can introduce bias. Pending is rejected
    because pending outcomes would change the timing of adaptive decisions.
    """

    def __init__(
        self,
        distribution_function: Callable[[Tensor, Tensor], Distribution],
        sample_function: Callable[[Distribution, Tensor], Tensor],
        particles: Tensor,
        base_samples: Tensor,
        followup_designs: Tensor,
        followup_base_samples: Tensor,
        *,
        utilities: Tensor | None = None,
        losses: Tensor | None = None,
        weights: Tensor | None = None,
        followup_costs: Tensor | None = None,
        allow_stop: bool = True,
    ) -> None:
        super().__init__(
            distribution_function,
            sample_function,
            particles,
            base_samples,
            utilities=utilities,
            losses=losses,
            weights=weights,
        )
        if (
            followup_designs.ndim != 3
            or not followup_designs.numel()
            or not followup_designs.is_floating_point()
            or not torch.isfinite(followup_designs).all()
            or followup_base_samples.ndim < 2
            or followup_base_samples.shape[1] != particles.shape[0]
            or not followup_base_samples.numel()
            or not followup_base_samples.is_floating_point()
            or not torch.isfinite(followup_base_samples).all()
        ):
            raise ValueError("Invalid followup designs or base samples.")
        k = followup_designs.shape[0]
        if followup_costs is None:
            followup_costs = particles.new_zeros(k)
        if (
            followup_costs.shape != (k,)
            or not followup_costs.is_floating_point()
            or not torch.isfinite(followup_costs).all()
            or (followup_costs < 0).any()
        ):
            raise ValueError("Expected finite nonnegative followup costs (k,).")
        self.register_buffer("followup_designs", followup_designs.detach().clone())
        self.register_buffer(
            "followup_base_samples",
            followup_base_samples.to(particles.device)[:, self._active_particles].detach().clone(),
        )
        self.register_buffer("followup_costs", followup_costs.detach().clone())
        self.allow_stop = allow_stop

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        if X_pending is not None:
            raise ValueError("Two-stage design does not support pending observations.")
        super().set_X_pending(None)

    def forward(self, X: Tensor) -> Tensor:
        """Evaluate expected adaptive terminal utility minus current utility."""
        if X.shape[-1] != self.followup_designs.shape[-1]:
            raise ValueError("First and followup design dimensions must match.")
        log_weights = self.log_weights.to(X)
        weights = log_weights.exp()
        utilities = self.utilities.to(X)
        current = (weights @ utilities).amax(dim=-1)
        # (s2, k, generating particle, evaluated particle)
        followup = torch.stack(
            tuple(
                self._joint_log_likelihoods(
                    self.followup_designs.to(X), self.followup_base_samples
                )
            )
        )
        scores = []
        for first in self._joint_log_likelihoods(X):
            posterior = torch.log_softmax(first + log_weights, dim=-1)
            # (..., first generating particle, s2, k, second generating particle, h)
            combined = posterior[..., None, None, None, :] + followup
            evidence = torch.logsumexp(combined, dim=-1, keepdim=True)
            possible = evidence.isfinite()
            # A zero posterior generating weight can produce impossible branches.
            safe = torch.where(possible, combined, 0.0)
            terminal = (torch.softmax(safe, dim=-1) @ utilities).amax(dim=-1)
            second_value = (terminal * posterior.exp()[..., None, None, :]).sum(dim=-1)
            second_value = second_value.mean(dim=-2) - self.followup_costs.to(X)
            best = second_value.amax(dim=-1)
            if self.allow_stop:
                best = torch.maximum(best, (posterior.exp() @ utilities).amax(dim=-1))
            scores.append(((best - current) * weights).sum(dim=-1))
        return torch.stack(scores).mean(dim=0)


class RobustExperimentalDesign(AcquisitionFunction):
    """Aggregate joint design utility across explicitly supplied model scenarios.

    Each acquisition represents one prior, likelihood or utility scenario
    with a common design space and comparable linear-scale utility units.
    By default maximize the minimum scenario utility. Existing risk measures
    can be supplied instead. This is finite scenario robustness, not a
    continuous distributional ambiguity-set solver or a pooled-prior EIG.
    """

    def __init__(
        self,
        acquisitions: Sequence[AcquisitionFunction],
        *,
        risk: RiskMeasure | None = None,
    ) -> None:
        super().__init__(model=None)
        if not acquisitions:
            raise ValueError("Expected at least one scenario acquisition.")
        self.acquisitions = torch.nn.ModuleList(acquisitions)
        self.risk = WorstCase() if risk is None else risk

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        if X_pending is not None:
            raise ValueError("Set pending points on each compatible scenario acquisition.")
        super().set_X_pending(None)

    def scenario_utilities(self, X: Tensor) -> Tensor:
        """Return utilities with the final axis representing model scenarios."""
        values = torch.stack([acquisition(X) for acquisition in self.acquisitions], dim=-1)
        if values.shape != (*X.shape[:-2], len(self.acquisitions)):
            raise ValueError("Expected one utility per design batch and scenario.")
        if not torch.isfinite(values).all():
            raise ValueError("Expected finite scenario utilities.")
        return values

    def forward(self, X: Tensor) -> Tensor:
        """Aggregate scenario utilities with the selected risk measure."""
        values = self.risk(self.scenario_utilities(X))
        if values.shape != X.shape[:-2] or not torch.isfinite(values).all():
            raise ValueError("Risk measure must return one finite utility per design batch.")
        return values
