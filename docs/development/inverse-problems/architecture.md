# Architecture and reuse boundaries

[Current public API and migration guide](../../guide/38_inverse_problems.md) · [Completion ledger](implementation-status.md)

## Initial inventory (main 38859349f97fd1b92a72d06f73d33146b2d07a01)

| Existing module | Observed symbols or responsibility | Proposed action |
| --- | --- | --- |
| physics/calibration.py | GaussianCalibration, fit_calibration_map, calibration_laplace | Reuse |
| physics/calibration.py | sample_calibration_mcmc, fit_calibration_variational | Reuse before adding samplers |
| physics/calibration.py | calibration_identifiability, calibration_split_rhat, calibration_predictive_moments | Reuse and audit diagnostics |
| physics/calibration.py | calibration_prior_sensitivity, calibration_posterior_sensitivity, sample_calibration_prediction | Reuse |
| physics/parameters.py | PhysicalParameter | Reuse transforms where suitable |
| physics/discrepancy.py | Existing discrepancy module | Inspect semantics |
| functional | FunctionalData, coordinate_posterior, curve_covariance, make_functional_output_gp | Reuse |
| uq, sensitivity, uncertainty | Existing UQ modules | Audit public contracts |
| acquisition, temporal, workflow, configuration, discovery | Existing integration surfaces | Audit before registration |

This is a source inventory, not a runtime compatibility claim. Phase 1 must inspect
signatures, tests, docs, exports, existing experimental design and transitive dependencies.

## Original design boundaries

A small inverse namespace may own problem/result contracts, inference orchestration,
surrogate likelihoods, active inference and optional adapters. Exact names are provisional.
Do not move existing calibration APIs merely for naming consistency. Prefer composition,
thin wrappers and public exports; keep existing imports valid. Forward models accept
callables or BoTorch models through explicit adapters. Do not require a GP for classical
inference. Use torch tensors and distributions by default; optional backends imported lazily.
Expose fit/infer semantics appropriate to the task rather than forcing GP fit semantics
on posterior samplers. Separate simulator, observation operator, likelihood, inference
algorithm, acquisition and diagnostics. Persist only safe, explicit data/configuration;
never deserialize untrusted executable objects. No new mandatory heavy dependencies
without an evidence-backed decision. Reuse existing CI and notebook manifests.

## Linear Gaussian calibration

Audited main `7d746d225b98e49787e0ea265db3b541a62973b1`. Keep the public
namespaces. The executable prototype is [a regression test](../../../tests/physics/test_inverse_linear_gaussian.py).
It exercises the actual calibration object and the experimental design update together.
The existing test_linear_gaussian_calibration in test_physics_calibration.py
uses a hand-written target and a standard normal prior.

### Reuse matrix

Paths are relative to src/robotorchan. Test names below refer to tests in the
corresponding area. Rows describe source contracts unless [measured in the prototype](implementation-status.md#deterministic-smoke-evidence).

| Surface | Existing contract and evidence | Decision and remaining boundary |
| --- | --- | --- |
| physics.GaussianCalibration | inputs (n,d), observed (n,), mean(X,theta), discrepancy(X,Z,theta), scalar or (n,) positive variance, scalar log_prior. See [guide](../../guide/physics_calibration.md), Notebook 97 and test_physics_calibration. | Reuse log_likelihood for normalized conditional density and __call__ for unnormalized target. Full observation R can go directly to gaussian_calibration_log_likelihood. Keep measurement error separate from discrepancy because conditional_prediction propagates the latter to new points. |
| physics.fit_calibration_map, calibration_laplace | Scalar differentiable target, vector start, LBFGS with strong Wolfe search, then negative Hessian at an interior mode. | Reuse both. Check gradient separately. A proper prior can supply curvature in a data-null direction. |
| physics.sample_calibration_mcmc, fit_calibration_variational | Random walk returns chain × draw × parameter. Reparameterized diagonal Gaussian uses noisy reverse KL objective. Both accept generator. | Keep baselines. calibration_split_rhat is classical. Add rank/folded diagnostics and bulk/tail ESS before convergence claims. Diagonal VI cannot recover the measured off-diagonal covariance. |
| physics.calibration_identifiability, calibration_prior_sensitivity, calibration_posterior_sensitivity | Fixed-covariance whitened Jacobian SVD, alternative-prior modes and posterior approximations. | Reuse for local confounding and prior dependence. Rank ignores covariance derivatives and global symmetries. |
| physics.calibration_predictive_moments, sample_calibration_prediction | Combine conditional moments by total covariance or draw joint predictions per parameter draw. | Preserve dependence across outputs. Avoid adding measurement noise to already noisy predictions. |
| physics.PhysicalParameter, physics/discrepancy.py | value_from_raw and raw_log_prior handle constrained coordinates and Jacobian. AffinePhysicalLaw and ModulatedResidualKernel compose physical trends and residual structure (test_discrepancy). | Reuse transforms once in raw-space sampling. State coordinates for MAP. Keep kernel parameters distinct from physical parameters. A residual GP can absorb a physical trend. |
| functional.FunctionalData, make_functional_output_gp | True mask identifies observed entries, per-value noise. [Functional guide](../../guide/37_functional_gp.md). | Reuse representation. Phase 12 must apply one index order to observations, predicted means and both covariance axes, and specify quadrature weights. |
| functional.coordinate_posterior, curve_covariance | Scalar coordinate GP at X and grid gives latent [...,q,k], candidate-major joint [...,qk,qk], optional residual and observation terms and byte cap (test_functional_uncertainty). | Reuse full covariance. Combine independent R + K once. Require cross terms for dependent errors. |
| temporal.LinearStateSpace, kalman_filter, kalman_smoother | Filter returns joint log_likelihood via innovations, supports irregular times and NaN gaps, stationary default or initial_state (test_state_space). | Reuse for centered linear Gaussian trajectories. multivariate_kalman_filter and bootstrap_particle_filter merit separate validation. A particle log estimate needs pseudo-marginal safeguards. |
| acquisition.active_learning.parameter_design.gaussian_parameter_posterior_covariance, gaussian_parameter_information_gain | Sensitivity, parameter covariance and joint observation covariance determine update and entropy reduction without outcomes (test_parameter_design). | Reuse module functions directly. Updating the mean still needs data. Never update twice on one batch. |
| acquisition.make_calibration_information_gain, make_particle_calibration_information_gain | Gaussian linearization with frozen conditional covariance, or weighted joint draws with base samples (test_particle_information). Both accept pending points. | Reuse for new physical experiments. Emulator queries instead reduce uncertainty about the posterior at fixed observed data. Keep costs and variables separate. |
| uq.propagate_uncertainty, sensitivity.posterior_sobol_indices | Callable or Model with input draws/distributions, optional weights and model uncertainty. Sobol path draws use a Model and joint point cap (tests/uq/test_propagation and test_posterior_sensitivity). | Reuse forward propagation on posterior draws. GP path uncertainty differs from parameter uncertainty. Avoid independent-input Sobol interpretations for correlated posteriors. |
| uncertainty.CorrelatedGaussianPerturbation, EmpiricalScenarios | Input scenarios around robust BO candidates. | Keep perturbations distinct from priors over fixed unknowns. |
| configuration.build_component, discovery.describe_component, workflow.ProblemSpec | Analysis already configures fit_calibration_map. Acquisition references include gaussian_calibration and multivariate_normal (test_configuration_scientific). | Defer new registration to Phase 18. Keep references explicit and preserve Study semantics. |

Phase 2 should test finite values, simulator failure, mask, batch/event and dtype/device
contracts around the existing callables before choosing any new namespace. In Phase 7
use public BoTorch Model.posterior with observation_noise=False for latent predictions.
A callable remains sufficient for the direct baseline.

## Continuous inverse problems

`robotorchan.inverse.InverseProblem` describes one fixed observation event
shared by a batch of candidate parameters. Bind fixed experimental inputs in
the forward callable. A separate observation operator can map a simulated
state to measurements. Both callbacks are vectorized over all leading
parameter axes. No batch axis is inferred from observations.

```python
import torch
from robotorchan.inverse import InverseProblem
from robotorchan.physics import gaussian_calibration_log_likelihood

y = torch.tensor([1.0, float("nan"), 3.0], dtype=torch.double)
a = y.new_tensor([1.0, -1.0, 2.0])
problem = InverseProblem(
    parameter_dim=1, observed=y, mask=y.isfinite(), forward=lambda theta: theta * a
)
result = problem.evaluate(y.new_tensor([1.2]))
r = y.new_tensor([[1.0, 0.0, 0.5], [0.0, 2.0, 0.0], [0.5, 0.0, 1.0]])
i = result.indices
log_likelihood = gaussian_calibration_log_likelihood(result.observed, result.predicted, r[i][:, i])
```

- Parameters have shape [..., d]. Omit bounds for unconstrained coordinates.
  A finite [2, d] box uses the existing continuous validate_bounds utility
  and includes both endpoints. It defines admissible inputs only. Handle prior
  support before evaluation and use appropriate transforms for unconstrained
  solvers. robotorchan.study.SearchSpace also carries discrete optimization semantics
  that do not apply to this continuous contract.
- Supply at least one event axis, including [1] for a scalar observation.
  FunctionalData.values and its True-means-observed mask can provide the
  event tensors when the full collection is observed together. The caller
  retains grid, units, noise model and discretization choices.
- InverseEvaluation holds theta, selected observed [m], predicted [..., m]
  and flattened indices in row-major order. Residual is observed minus
  predicted. The example uses one candidate because the existing Gaussian
  helper takes vectors. Keep the native CalibrationResult, CalibrationMCMCResult
  and CalibrationVIResult for solver-specific diagnostics.
- Treat input tensors as immutable. No implicit casts, clipping, retries,
  imputation or invalid-candidate penalties. Invalid inputs fail before the
  simulator runs. Callback exceptions propagate and nonfinite output anywhere
  rejects the whole batch. A successful evaluation preserves autograd.
- Native BoTorch posterior adapters remain Phase 7 work. The direct callable
  does not assume a GP, a likelihood or an acquisition function.

## Priors and additive observation errors

Use `InversePosterior` with one continuous torch distribution over physical
parameters. It can be passed directly to the existing scalar calibration
solvers. For example, consider a positive slope measured with correlated noise.

```python
import torch
from torch.distributions import Independent, LogNormal, StudentT, transforms

from robotorchan.inverse import InversePosterior, InverseProblem

y = torch.tensor([1.0, 2.0], dtype=torch.double)
design = y.new_tensor([1.0, 2.5])
problem = InverseProblem(parameter_dim=1, observed=y, forward=lambda theta: theta * design)
prior = Independent(LogNormal(y.new_zeros(1), 1.0), 1)
target = InversePosterior(
    problem=problem,
    prior=prior,
    noise=y.new_tensor([[0.4, 0.1], [0.1, 0.3]]),
    transform=transforms.ExpTransform(),
)
raw_log_target = target(y.new_zeros(1))
physical_log_likelihoods = target.log_likelihood(y.new_tensor([[1.0], [2.0]]))

errors = Independent(StudentT(5.0, torch.zeros_like(y), 0.2), 1)
robust = InversePosterior(problem=problem, prior=prior, noise=errors)
physical_log_target = robust(y.new_ones(1))
```

The deterministic forward model defines a location family. Supply either
a positive definite Gaussian covariance over the full flattened event, or
a normalized joint distribution of observed minus predicted over retained
entries only. Both distributions require empty batch shape and one vector
event. Use the observations' dtype and device for all distribution parameters.
For a masked covariance, select the same principal submatrix for every
candidate. This marginalizes the missing observations. Direct vector calls
reuse gaussian_calibration_log_likelihood. Batches use the same torch
MultivariateNormal density with shared covariance.

A target call accepts a single vector. Bounds and prior support can exclude
a proposal before forward evaluation. The resulting log posterior omits the
evidence and any normalization for restricting the prior to the box.
log_likelihood always accepts physical parameters, even with a transform.
For a bijection T the raw log target adds log |det DT| to the physical
log target at T(raw). Coordinatewise log derivatives are summed once.
Choose a bijection covering the intended support. A raw MAP may differ from
the physical MAP. Do not also add PhysicalParameter.raw_log_prior, which
already accounts for its scalar Jacobian.

Keep GaussianCalibration for parameter-dependent GP discrepancy and conditional
prediction. This direct target assumes fixed additive error laws independent of
the parameters. Surrogate integration is opt-in. Simulator noise remains separate.

## Multistart estimation in physical coordinates

Pass explicit starts of shape [restarts, d] in the observations' dtype and
device. For example, both signs of a square root can explain one measurement.

```python
import torch
from torch.distributions import Independent, Normal

from robotorchan.inverse import (
    InversePosterior,
    InverseProblem,
    fit_inverse_least_squares,
    fit_inverse_map,
)

y = torch.tensor([4.0], dtype=torch.double)
problem = InverseProblem(
    parameter_dim=1, observed=y, forward=torch.square, bounds=y.new_tensor([[-3.0], [3.0]])
)
standard = Independent(Normal(y.new_zeros(1), 1.0), 1)
target = InversePosterior(problem=problem, prior=standard, noise=standard)
starts = y.new_tensor([[0.0], [-1.5], [1.5]])
ls = fit_inverse_least_squares(problem, starts)
fit = fit_inverse_map(target, starts)
print(ls.estimates, fit.estimates, fit.projected_gradient_norms, fit.evaluations)
```

The least squares loss is half the sum of squared retained residuals in
observation units. MAP minimizes the negative physical log target, including
the prior. Use InversePosterior for correlated noise. A transformed target
has a different density, so fit_inverse_map requires transform=None.
For an explicit raw-coordinate mode use fit_calibration_map directly.

- Without bounds both estimators reuse physics.fit_calibration_map and its
  strong Wolfe LBFGS search. The least squares score is the unit-variance
  Gaussian log likelihood up to a constant. With a finite box, use public
  botorch.optim.scipy_minimize (L-BFGS-B) to allow exact boundary solutions.
  The objective is a scalar function of a parameter vector. It has no GP
  or acquisition function requirement. SciPy uses host-side optimization.
- InverseFit keeps one row per start. Check losses, projected_gradient_norms,
  and reports before using estimate. The norm is the Euclidean norm of the
  feasible descent direction after zeroing components pointing out of the
  box at active bounds. Interior points use the full gradient. Bounded reports
  include termination status and message. Unbounded reports are None because
  the existing calibration solver does not expose a termination code.
- best_index selects the first lowest loss even when an iteration limit
  stopped a run. A stationary point need not be a minimum. Compare restarts
  and check curvature. Use physics.calibration_laplace only at an interior
  stationary mode with positive definite negative log posterior Hessian.
  A local Gaussian cannot represent both signs in the example.
- Use deterministic differentiable objectives finite across the search
  region. A box must lie within the finite prior and likelihood domains.
  Starts outside the box, nonfinite objectives and simulator exceptions
  abort the fit. No infeasible start is silently projected or penalized.

## Sampling in inference coordinates

Use physics.sample_calibration_mcmc with an InversePosterior and a local
torch.Generator for the existing random-walk baseline. Install
`pip install -e ".[inverse-sampling]"` for Pyro and ArviZ Stats.
The optional libraries are imported only by the corresponding functions.

```python
import torch
from torch.distributions import Independent, LogNormal, Normal, transforms

from robotorchan.inverse import (
    InversePosterior,
    InverseProblem,
    inverse_chain_diagnostics,
    sample_inverse_pyro,
)

y = torch.ones(1, dtype=torch.double)
zero = torch.zeros_like(y)
target = InversePosterior(
    problem=InverseProblem(parameter_dim=1, observed=y, forward=torch.log),
    prior=Independent(LogNormal(zero, 1.0), 1),
    noise=Independent(Normal(zero, 1.0), 1),
    transform=transforms.ExpTransform(),
)
starts = y.new_tensor([[-1.0], [0.0], [1.0], [2.0]])
result = sample_inverse_pyro(target, starts, seed=1000, method="nuts", warmup=150, num_samples=500)
diagnostics = inverse_chain_diagnostics(result.samples)
physical_draws = result.samples.exp()
```

- Each row initializes a separate CPU chain. Pyro runs serially with a
  fresh kernel per chain, using one seeded torch CPU stream that advances
  between chains. The caller's torch RNG state is restored on exit. Use
  deterministic callbacks and avoid concurrent global RNG changes. Keep
  versions and hardware fixed for replay.
- Pyro receives the negative scalar log target directly. It applies no
  additional transformation. Starts and retained samples are in the same
  coordinates, with shape [chains, parameters] and [chains, draws, parameters].
  Transform draws explicitly for physical summaries. The target must be
  smooth with finite potential and gradients along trajectories. Use a
  support-matching bijection for constrained parameters. Hard rejections
  are supported by the random walk. A nonfinite Pyro potential fails the run.
- PyroSamplingResult extends CalibrationMCMCResult with method, seed,
  warmup, per-chain evaluation counts and retained divergence indices.
  Inspect Pyro's reported acceptance rates separately from the adaptation
  target. Neither high acceptance nor zero divergences ensures mixing.
- inverse_chain_diagnostics accepts either sampler's draws. ArviZ Stats
  computes rank-normalized split R-hat with folding, bulk ESS and tail ESS
  at 5% and 95%. Calculations use CPU float64 and return the input dtype
  and device. Any constant chain flags that coordinate with infinite R-hat
  and unavailable ESS. Retain calibration_split_rhat for classical comparisons.
  Inspect mode coverage, R-hat and both ESS measures for key quantities.
- For method="hmc", trajectory_length=None preserves Pyro's default.
  On a standardized Gaussian, exact Hamiltonian flow with unit mass returns
  to its start after 2π. A quarter-period (π/2) instead gives a position
  determined by the refreshed momentum. Adaptation and discretization change
  this idealization. Compare diagnostics before using a fixed length. NUTS
  chooses its path dynamically and rejects a trajectory_length argument.

## Tempered SMC and diagonal VI

Use `sample_inverse_smc` for a fixed dataset and a deterministic, vectorized
forward model. The prior must support independent torch draws on CPU.
For comparison, use `physics.fit_calibration_variational` on the same target.

```python
import torch
from torch.distributions import Independent, Normal

from robotorchan.inverse import InversePosterior, InverseProblem, sample_inverse_smc
from robotorchan.physics import fit_calibration_variational

y = torch.ones(1, dtype=torch.double)
target = InversePosterior(
    problem=InverseProblem(parameter_dim=2, observed=y, forward=lambda x: x.sum(-1, keepdim=True)),
    prior=Independent(Normal(y.new_zeros(2), 1.0), 1),
    noise=Independent(Normal(y.new_zeros(1), 0.5), 1),
)
result = sample_inverse_smc(target, seed=1000, num_particles=4096)
x, w = result.particles, result.weights
mean = w @ x
centered = x - mean
covariance = centered.mT @ (w[:, None] * centered)
vi = fit_calibration_variational(
    target,
    y.new_zeros(2),
    num_steps=250,
    mc_samples=16,
    generator=torch.Generator().manual_seed(1000),
)
```

### Reuse decisions

- The existing calibration VI maximizes a Monte Carlo estimate of expected
  log target plus diagonal Gaussian entropy, omitting the constant
  d/2 log(2πe). Its history is a noisy optimization trace. The reverse-KL
  optimum can underestimate marginal variance and cannot represent posterior
  correlation. Retain its existing posterior and history types. Supply
  unconstrained coordinates with finite density throughout the Gaussian support.
- The temporal bootstrap filter advances a latent state across observations.
  Finite-hypothesis updates take normalized observation laws. Neither supplies
  adaptive powers of a fixed likelihood or a move kernel invariant to each
  intermediate posterior. The new sampler uses InversePosterior.log_likelihood,
  torch distributions, softmax and multinomial resampling directly. The
  existing symmetric random walk would need a different acceptance ratio.
- SMC targets the physical prior times the box indicator times likelihood
  raised to β. It samples physical parameters directly even if the target
  has a raw transform. No Jacobian is needed in these coordinates. Convert
  raw VI draws to physical coordinates before comparing transformed problems.

### Schedule and diagnostics

Each stage starts equally weighted. Increase β from zero toward one using
bisection. Normalize Δβ times the centered log likelihood with softmax.
The ESS target is ess_fraction times the number with finite likelihood
inside bounds, since any positive increment excludes the rest. Stop at
one when its ESS meets the target. Empty support, failure to advance and
stage exhaustion raise errors. A small surviving count is a warning even
if the population is later replenished.

After every intermediate update, resample with replacement. At one retain
the weighted population unless hard exclusions require resampling. Each
resampling is followed by move_steps independent-prior Metropolis sweeps.
Prior factors cancel, leaving β times the proposed minus current log
likelihood for the log acceptance ratio. Proposals outside bounds never
call the simulator. Concentrated likelihoods can cause low acceptance.

Use final weights for summaries. Diagnostic stage_weights and ESS are
pre-resampling float64 values in temperature order. acceptance_rates maps
to temperatures[resampled]. This weight ESS is distinct from MCMC ESS and
does not measure particle ancestry. The seed scopes torch CPU randomness.
The algorithm has no evidence API. Its adaptive schedule, possible prior
truncation and normalization estimator require separate evidence validation.

## BoTorch forward surrogates

Use a deterministic callable directly or wrap a native BoTorch Model in
`BoTorchForward`. This adapter only queries the public latent posterior.
It adds no GP training interface or model registry entry. Fit and configure
the model separately. For an explicit plug-in baseline, keep the observation
law and prior fixed and change only the forward callable.

```python
from dataclasses import replace

import torch
from botorch.models import SingleTaskGP
from torch.distributions import Independent, Normal

from robotorchan.inverse import (
    BoTorchForward,
    InversePosterior,
    InverseProblem,
    evaluate_surrogate,
    fit_inverse_map,
)


def simulate(theta):
    return theta + 0.1 * torch.sin(2 * torch.pi * theta)


y = torch.tensor([0.6], dtype=torch.double)
problem = InverseProblem(
    parameter_dim=1, observed=y, forward=simulate, bounds=y.new_tensor([[0.0], [1.0]])
)
direct = InversePosterior(
    problem=problem,
    prior=Independent(Normal(y.new_tensor([0.5]), 0.35), 1),
    noise=Independent(Normal(y.new_zeros(1), 0.08), 1),
)
x = torch.linspace(0, 1, 25, dtype=y.dtype)[:, None]
model_data = simulate(x)
model = SingleTaskGP(x, model_data, torch.full_like(x, 1e-6))
surrogate = replace(problem, forward=BoTorchForward(model))
plugin = replace(direct, problem=surrogate)
starts = y.new_tensor([[0.2], [0.5], [0.8]])
direct_map = fit_inverse_map(direct, starts)
plugin_map = fit_inverse_map(plugin, starts)
evaluation, latent_covariance = evaluate_surrogate(surrogate, plugin_map.estimate)
```

This example conditions on 25 observations with a fixed training variance
of 1e-6 and uses the initial GP hyperparameters. Measurement noise SD is
0.08. The plug-in log likelihood uses only the latent prediction mean.
It can be overconfident where the simulator is poorly approximated.
See [integrated likelihoods](#integrated-likelihoods) for the marginal model.

- Each physical parameter vector is a separate candidate for inference.
  For input [..., d], the default query is [..., 1, d] and the returned
  mean has event shape [m]. An explicit input_map must produce [..., q, p]
  and preserves both event axes [q, m], even for one output. For instance,
  `lambda t: t.unsqueeze(-2) + offsets` can query q locations jointly.
  The model must expose an empty model batch shape. Align its device and
  dtype with the observations. No implicit coordinate conversion is applied.
- `BoTorchForward.posterior` returns the native posterior before observation
  masking. `evaluate_surrogate` queries it once with observation_noise=False.
  It reuses functional.curve_covariance and reduction.output.joint_covariance
  for supported Gaussian and linear-output posteriors. The dense matrix is
  flattened in query-major order and indexed on both axes by the retained
  observation indices. For k retained values its shape is [..., k, k].
  max_covariance_bytes limits the full dense matrix before selection.
- A model that supplies only a mean may still be used for plug-in inference.
  Unsupported joint representations raise an error. A general observation
  operator can act on the plug-in mean, but moments through that operator
  require an explicit probabilistic mapping. No diagonal substitute or
  implicit noise term is used.

## Integrated likelihoods

Continue the SingleTaskGP example above. Compare at identical physical
parameters and keep the measurement law and discrepancy fixed.

```python
baseline = replace(plugin, discrepancy_covariance=y.new_tensor([[0.02**2]]))
integrated = replace(baseline, marginalize_surrogate=True, max_covariance_bytes=1024)
log_plugin = baseline.log_likelihood(starts)
log_integrated = integrated.log_likelihood(starts)
integrated_map = fit_inverse_map(integrated, starts)
```

Use this model only when measurement error, centered Gaussian discrepancy
and latent GP error are independent conditional on the parameters and
training data. In observation units, let R denote measurement covariance,
D the optional fixed discrepancy covariance and K the latent covariance
returned by evaluate_surrogate. For Gaussian errors the normalized density
has mean GP mean plus measurement bias and covariance R + D + K. The
baseline omits K. The log determinant depends on the candidate and must
remain in the target. A tensor R and positive semidefinite D use the full
flattened event before masking. MultivariateNormal and Independent(Normal)
use the retained event, including any nonzero location.

Use BoTorchForward with the Phase 7 joint moment restrictions. The byte
limit covers one dense latent covariance before masking. Factorization
and quadrature require additional memory. Do not include K or D again in R,
or add training noise to the latent prediction. GP hyperparameters stay
fixed. Correlated error sources require a joint model. Increasing D can
hide parameter effects, so check sensitivity to the discrepancy assumption.
Use GaussianCalibration for parameter-dependent discrepancy prediction.

For other continuous additive noise distributions supply quadrature_order
(2–128) when adding Gaussian uncertainty. For small events the UQ
Gauss-Hermite rule integrates the error **density** over a Cholesky
transform of standard normal nodes, with logsumexp over weighted terms.
The added covariance must be positive definite. Cost grows as order to
the number of retained entries, capped at 65,536 nodes per candidate.
Double the order and check log likelihoods and posterior summaries against
an independent reference. Narrow peaks and restricted support can be missed
entirely. A fixed rule gives a deterministic approximation for inference,
with no automatic accuracy guarantee.

## Posterior-weighted simulation design

The observation y stays fixed. Spend the next simulator call at a physical
parameter value to improve a scalar GP where the current inverse posterior
has mass. Continue the integrated example above with a larger covariance
budget for the grid. The simulator training variance is 1e-6, independent
of the physical measurement variance 0.08² and discrepancy variance 0.02².

```python
from botorch.optim import optimize_acqf

from robotorchan.inverse import make_inverse_variance_reduction
from robotorchan.physics.integral import trapezoid_weights

ref = torch.linspace(0, 1, 129, dtype=y.dtype)[:, None]
acq = make_inverse_variance_reduction(
    replace(integrated, max_covariance_bytes=4096),
    ref,
    quadrature_weights=trapezoid_weights(ref[:, 0]),
    simulator_variance=1e-6,
)
candidate, score = optimize_acqf(
    acq,
    bounds=problem.bounds,
    q=1,
    num_restarts=3,
    batch_initial_conditions=starts[:, None],
)
new_x = torch.cat((x, candidate))
new_y = torch.cat((model_data, simulate(candidate)))
updated_gp = SingleTaskGP(new_x, new_y, torch.full_like(new_y, 1e-6))
updated = replace(
    integrated,
    max_covariance_bytes=4096,
    problem=replace(problem, forward=BoTorchForward(updated_gp)),
)
```

Rebuild the acquisition with the updated posterior after each round.
Count every simulator call, including initialization. Use physical bounds
and feasible candidates in the optimizer. For a finite pool call
`acq.measurement_scores(pool)`, excluding previously measured rows.
Use `set_X_pending` for launched calls. The previous posterior weights
stay frozen until the results arrive.

For reference points z in the prior support, normalize the products of
physical volume, prior density and likelihood
at z. Sum the log weights, prior log density and target.log_likelihood before applying softmax. The inference-coordinate Jacobian does
not enter a physical grid. For importance points include the inverse
proposal density in quadrature_weights. Equal volumes are appropriate
for a regular midpoint grid. Do not weight posterior draws a second time.

The factory returns the existing qFunctionalVariance in scalar mode.
It computes the weighted reduction in forward prediction variance per
new evaluation, accounting for cross-covariance and joint batch redundancy
by Gaussian conditioning. With fixed GP hyperparameters this is the
reduction in squared emulator prediction risk averaged under the current
discretized parameter posterior. It approximates the importance of
simulation error for inference. It ignores changes in posterior weights,
likelihood sensitivity and normalization after the next call. Narrow or
unseen modes can receive negligible weight. Check a space-filling baseline.

Use a scalar Gaussian BoTorchForward in physical coordinates with no
input map or observation operator. The joint covariance must fit in
memory, including the reference set and any pending points. The Phase 8
byte limit applies to likelihood evaluation only. The scalar functional
API already provides explicit quadrature weights, simulation variance,
pending conditioning and pool scores. BoTorch's qNegIntegratedPosteriorVariance
uses an empirical reference measure. The temporal criteria have a temporal
design contract. Calibration EIG and particle design concern new physical
measurements. None of these require a new registry entry here.

The comparison script also fits a scalar GP directly to the log likelihood
at the same observations. If its latent mean and variance are m and v,
the expected unnormalized density is prior times exp(m + v/2). For one
candidate, let r be the reduction in log likelihood variance at a node.
The conditional mean shifts by a zero-mean Gaussian with variance r,
leaving variance v − r. By total variance, the expected reduction in
unnormalized density variance is the squared expected density times
expm1(r). The script ranks the sum on equal-volume nodes in log space,
omitting the common cell width. This model depends on y and can overweight
high-variance tails. It targets a different quantity from local posterior
times variance and from weighted forward prediction risk.

## Likelihood-free inference

Use InverseProblem with a simulator that independently generates **complete
observations** for every physical parameter row. Include simulator variability
and measurement error once. Any observation_operator is applied to simulated
outputs before selecting observed entries. Apply a deterministic row-wise
summary to both simulated and real data after masking.

```python
import torch
from torch.distributions import Independent, Normal

from robotorchan.inverse import (
    InverseProblem,
    gaussian_synthetic_log_likelihood,
    sample_rejection_abc,
)


def simulate_readings(theta):
    return theta + torch.randn(len(theta), 2, dtype=theta.dtype)


def average(readings):
    return readings.mean(-1, keepdim=True)


y = torch.tensor([0.0, 2.0], dtype=torch.double)
problem = InverseProblem(parameter_dim=1, observed=y, forward=simulate_readings)
prior = Independent(Normal(y.new_zeros(1), 1.0), 1)
abc = sample_rejection_abc(
    problem, prior, num_proposals=131072, seed=1000, tolerance=0.25, summary=average
)
if len(abc.samples) >= 2:
    mean = abc.samples.mean(0)
    variance = abc.samples.var(0)
synthetic = gaussian_synthetic_log_likelihood(
    problem, y.new_tensor([0.5]), num_replicates=100, seed=1000
)
```

### Rejection ABC

The approximate Bayesian computation (ABC) target in physical coordinates
is proportional to prior density inside the bounds times the probability
that simulated and observed summaries are within the inclusive tolerance.
The default summary retains the whole flattened event. A summary maps
[m] and [n,m] to [s] and [n,s]. A custom distance receives the simulated
[n,s] and observed [s] and returns [n] finite nonnegative values. Default
Euclidean distance depends on units. Choose meaningful scales before
fixing the tolerance. Zero tolerance can work for exact discrete matches.

Use a continuous torch prior with one vector event. Draw num_proposals
once, simulate only in-bounds rows and retain accepted parameters without
resampling. RejectionABCResult.samples and distances contain accepted rows
in order. The acceptance_rate denominator is all proposals. evaluations
counts simulated rows. An empty result means that the budget yielded no
accepted samples. Report that outcome before considering more proposals.
Changing the tolerance changes the posterior. A sufficient summary can
still have tolerance bias. A lossy summary can discard information even
as the tolerance approaches zero.

### Gaussian synthetic likelihood

At one physical theta, request independent replicate observations. Fit
the sample mean and covariance (divisor n − 1) of their summaries. Evaluate
the normalized Gaussian log density of the observed summary with the
existing Gaussian calibration helper. SyntheticLikelihoodResult includes
the score, estimated moments, seed and simulation count. Supply more
replicates than summary coordinates. Constant, rank-deficient or nonfinite
moments fail without jitter. Prefer many more replicates than dimensions
and check stability across seeds. Non-Gaussian summaries introduce model
error even with unlimited simulations.

Both routines run a single vectorized batch on CPU float32 or float64
without gradients. The seed scopes torch CPU randomness and restores it
on exit. It does not control external solvers, NumPy or Python RNGs.
Simulators must draw independent noise per row, including repeated theta.
A fixed replay seed does not make the synthetic score exact. This random
plug-in density has no unbiasedness guarantee. Do not pass it to standard
MCMC or the deterministic tempered SMC target.

Reuse the SMC physical prior draw and box filter. SimulatorAdapter covers
deterministic scalar callbacks. UQ sample_inputs supports selected input
laws and optional quasi-random designs. Here independent prior draws and
replicated outputs are needed. The design likelihood adapters describe
future experiments. Neither a BoTorch surrogate nor a neural training
backend is required for this direct baseline.

## Neural SBI adapters

Install the optional backend with `python -m pip install -e ".[inverse-sbi]"`.
The core inverse namespace and likelihood-free baselines work without it.
The adapter targets sbi 0.28.1 through the 0.28 series. These releases use
NPE, NLE and NRE for the former SNPE, SNLE and SNRE trainer names.

| fit_inverse_sbi method | Learned quantity for simulated pairs (theta, x) | Native posterior |
| --- | --- | --- |
| SNPE | Conditional posterior density of theta given x | DirectPosterior |
| SNLE | Conditional likelihood density of x given theta | MCMCPosterior using the prior and learned likelihood |
| SNRE | Joint to product-of-marginals ratio via contrastive classification | MCMCPosterior using the prior and learned ratio |

The methods identify estimator families. The adapter performs **one
prior-predictive round**. Do not replace the prior with a proposal fitted
to the observation. That changes the training distribution and can require
proposal corrections. Use the upstream trainers directly for sequential
rounds, custom networks or non-default samplers. Neural inference uses
no GP fit and never changes a BoTorch model.

```python
import torch
from torch.distributions import Independent, Normal

from robotorchan.inverse import InverseProblem, fit_inverse_sbi


def simulate(theta):
    return theta + torch.randn(len(theta), 2, dtype=theta.dtype)


y = torch.tensor([0.0, 2.0], dtype=torch.float32)
problem = InverseProblem(parameter_dim=1, observed=y, forward=simulate)
prior = Independent(Normal(y.new_zeros(1), 1.0), 1)
fit = fit_inverse_sbi(
    problem, prior, method="SNPE", num_simulations=1024, seed=1000, max_num_epochs=50
)
print(fit.epochs_trained, fit.converged, fit.outside_training_range)
if not fit.outside_training_range.any():
    grid = torch.linspace(-5, 5, 1001, dtype=y.dtype)[:, None]
    log_target = fit.posterior.potential(grid)
```

Use one CPU float32 physical vector event per prior draw. The default
torch dtype must also be float32 because the backend constructs its
network using that default. The adapter leaves global settings unchanged.
For bounded problems use a prior with explicit interval support contained in the box,
for example an Independent Uniform. A finite training sample cannot prove
that a wider prior is restricted to the box. The adapter rejects this
mismatch before simulation. It prepares a copy of the prior since sbi can
disable validation on the supplied distribution.

Each row generates an independent complete observation. Use the same
mask, observation operator and deterministic summary contract as rejection
ABC. Retained features form **one** vector observation. The adapter
passes the full simulated batch to append_simulations and delegates the
validation split, training and posterior construction to sbi. Use at least
20 rows for the default split. This minimum does not ensure training
quality. Training uses the backend defaults with an explicit epoch cap.
A temporary TensorBoard directory is removed on return. The seed scopes
torch CPU randomness for fitting. External RNGs and subsequent draws
require separate control.

SBIResult records the seed, call count, method, observed summary, epoch
count, validation stopping status and best validation loss. Loss values
are specific to each objective. Inspect outside_training_range before
using the posterior. This coordinatewise check applies
only to the supplied observation and can miss joint extrapolation or
holes in the training distribution. Validate posterior accuracy on
held-out simulations. In particular the default one-dimensional NPE
flow is restricted to Gaussian shapes.

The native posterior already conditions on the observed summary.
Use potential for unnormalized log scores without adding the prior again.
Calling sample on a likelihood or ratio posterior runs a separate sampler
whose chains and mixing need their own checks. The training convergence
flag concerns validation loss only.

## Functional inverse problems

Use a scalar coordinate GP per response channel. The training curves can
have different grids as in the [functional GP guide](../../guide/37_functional_gp.md).
Here the training data, measurement errors and prior use physical units.
This example keeps the GP's initial hyperparameters fixed.

```python
import torch
from torch.distributions import Independent, Uniform

from robotorchan.functional import FunctionalData, make_functional_output_gp
from robotorchan.inverse import (
    BoTorchForward,
    InverseProblem,
    LinearObservation,
    evaluate_surrogate,
    make_functional_inverse_posterior,
)
from robotorchan.physics.integral import trapezoid_weights

x = torch.linspace(0, 1, 10, dtype=torch.double)[:, None]
nodes = x.new_tensor([0, 0.1, 0.35, 0.8, 1])
training = FunctionalData(nodes, x * (1 + nodes.square()))
model = make_functional_output_gp(x, training)
grid = x.new_tensor([0.08, 0.23, 0.42, 0.47, 0.65, 0.9])
y = x.new_tensor([[0.43, torch.nan, 0.51, 0.52, 0.61, 0.78]])
data = FunctionalData(grid, y, y.isfinite(), torch.full_like(y, 0.05**2))
prior = Independent(Uniform(x.new_zeros(1), x.new_ones(1)), 1)
target = make_functional_inverse_posterior(model, data, prior)
log_density = target.log_likelihood(x[1:-1])
assert log_density.shape == (8,)

# A separate instrument observes an area over the whole physical interval.
t = torch.linspace(0, 1, 65, dtype=x.dtype).square()
area = InverseProblem(
    parameter_dim=1,
    observed=x.new_tensor([0.57]),
    forward=BoTorchForward(model, coordinate_grid=t),
    observation_operator=LinearObservation(trapezoid_weights(t)[None]),
)
measurement, latent = evaluate_surrogate(area, x[3])
assert measurement.predicted.shape == (1,) and latent.shape == (1, 1)
```

- The factory selects one observed curve. Specify the same channel index
  used to train the scalar GP for multichannel data. The final GP input
  column is the physical coordinate. The other columns are the unknowns.
  True entries select the grid and values before calling coordinate_posterior.
  This keeps masked endpoints out of the query. Retained nodes must be
  within the training coordinate range. No interpolation or extrapolation
  is implicit. Indices and any added discrepancy refer to the compact event.
- Provide positive measurement variances or a full-grid noise_covariance
  for the selected channel. Its retained principal block must be positive
  definite. Both axes follow the same increasing node order. Point sensors
  have no quadrature factor. The factory returns the Phase 8 integrated
  target with independent measurement and latent errors. Training noise
  enters through conditioning only. Joint K from curve_covariance includes
  cross-node terms, even with diagonal measurement errors.
- For an observed linear functional, give a finite matrix H with one
  row per measurement. LinearObservation maps the vector mean to H m and
  evaluate_surrogate propagates H K Hᵀ before applying any measurement
  mask. Supply noise and discrepancy to InversePosterior in measurement
  units. Physical trapezoid weights integrate model values on a declared
  grid. This does not impute missing observations. Refine the quadrature
  to check discretization. A single integral can also be checked with
  functional.curve_integral_moments. Packed physics operators describe
  GP training rows, a separate task from these observation projections.
- For multiple joint designs use BoTorchForward with input_map and
  coordinate_grid, an explicit [q, k] observed event and a matching mask.
  The full covariance uses design-major order. The byte cap covers each
  dense covariance before masking, including the projected matrix. Joint
  linear projection currently accepts only a single vector without input_map.
  Arbitrary callbacks remain plug-in only. Fixed-basis outputs still use
  the native posterior path without coordinate_grid.
- Phase 9 scalar design rejects coordinate inputs. Its simulator budget
  counts individual scalar calls. A curve design would need an explicit
  choice of nodes and cost. Temporal dynamics, experimental design and UQ
  propagation remain separate from the likelihood of fixed observations.

## Physics-informed inversion

Use [Gaussian calibration](../../guide/physics_calibration.md) for a scalar
physical response with a centered GP discrepancy. The inverse factory
binds independent PhysicalParameter priors and transforms to that existing
target. It accepts differentiable torch functions and evaluation-only
[simulators](../../guide/physics_informed_foundation.md).

```python
import torch
from gpytorch.priors import NormalPrior

from robotorchan.inverse import make_physical_calibration
from robotorchan.physics import PhysicalParameter, SimulatorAdapter

x = torch.linspace(-1, 1, 5, dtype=torch.double)[:, None]  # mm
y = 1.2 * x[:, 0]  # N
stiffness = PhysicalParameter(
    x.new_tensor(1.0), trainable=True, lower=0, upper=2, prior=NormalPrior(0.5, 0.5)
).double()
target = make_physical_calibration(
    x,
    y,
    parameters=[stiffness],
    physical_model=SimulatorAdapter(lambda row: row[0] * row[1]),
    discrepancy_covariance=lambda u, v, theta: 0.25 * u @ v.T,
    noise_variance=0.01,
)
raw = stiffness.raw_value.detach().reshape(1)
log_target = target(raw)
log_likelihood = target.log_likelihood(raw)
prediction = target.conditional_prediction(x.new_tensor([[0.8]]), raw)
assert prediction.mean.shape == (1,)
torch.testing.assert_close(log_target, log_likelihood + stiffness.raw_log_prior(raw[0]))
```

- The return value is GaussianCalibration. Its likelihood, target and
  conditional prediction all take **raw** vectors. The mean callback
  receives (X, theta) and returns [n]. The discrepancy callback receives
  (X, Z, theta) and returns a dense [n, m] covariance. Both see **physical**
  theta in the supplied order, including any inferred discrepancy scales.
  Fixed constants belong in the callbacks. Use matching floating dtype and
  device for all tensors and modules. No parameter assignments occur.
- The target sums PhysicalParameter.raw_log_prior once per coordinate.
  Each term contains its own Jacobian. A prior extending outside the open
  physical bounds is restricted up to a constant. The target omits both
  this normalization and the evidence. Proposals outside prior support
  have zero density. Numerical saturation at a bound raises an error.
  A raw mode can differ from a physical MAP. Transform each posterior
  draw with value_from_raw before computing physical summaries.
- A SimulatorAdapter receives one detached CPU row containing a design
  followed by the entire physical vector. It supports random-walk
  sample_calibration_mcmc. For gradients use a differentiable callback
  such as `lambda u, theta: theta[0] * u[:, 0]`. For dependent priors
  or other coordinate conventions use GaussianCalibration directly.
- Use scalar or per-observation positive measurement variances in squared
  output units. Subset missing rows consistently before construction.
  The independent discrepancy excludes measurement noise. A
  [ModulatedResidualKernel](../../guide/physics_discrepancy.md) in physical
  units can supply `kernel(u, v).to_dense()`. Each self covariance is
  checked for symmetry and positive semidefiniteness before adding noise.
  Cross blocks must form a valid joint kernel. Conditional prediction
  propagates the learned residual to new sites and excludes new noise.
  Use explicit numerical jitter if a degenerate latent prediction needs it.
- Here a random slope and stiffness affect the same trend. Inspect prior
  sensitivity as well as calibration_identifiability. Its whitened mean
  Jacobian holds covariance fixed and omits any information from covariance
  derivatives. A full local rank alone cannot demonstrate separation.
  The [numerical comparison](implementation-status.md#phase-13-evidence)
  contrasts the random slope with an equal-trace random offset.

## Dynamic inverse problems

Use StateSpaceNoise as the noise argument of InversePosterior for a
linear Gaussian trajectory. At a fixed physical parameter vector theta,
the measurement is a deterministic prediction plus H times a latent
state plus measurement error. The prediction can be a physical simulator
or a BoTorchForward mean. For a pure state model supply a zero prediction
with the correct batch and event shape.

```python
import torch
from torch.distributions import Independent, Normal

from robotorchan.inverse import InversePosterior, InverseProblem, StateSpaceNoise, fit_inverse_map
from robotorchan.physics import PhysicalLinearDynamics
from robotorchan.temporal import kalman_smoother

t = torch.tensor([0, 0.07, 0.25, 0.6, 1.1, 1.4, 2], dtype=torch.double)
y = t.new_tensor([0.9, 1.1, torch.nan, 0.7, 0.8, 0.4, 0.6])
problem = InverseProblem(
    parameter_dim=1,
    observed=y,
    mask=y.isfinite(),
    forward=lambda theta: theta * torch.ones_like(t),
)
noise = StateSpaceNoise(
    times=t,
    system=PhysicalLinearDynamics(t.new_zeros(1, 1), t.new_tensor([[0.12]]), t.new_ones(1, 1)),
    initial_moments=(t.new_tensor([0.2]), t.new_tensor([[0.36]])),
    noise_variance=t.new_tensor(0.04),
)
target = InversePosterior(
    problem=problem, noise=noise, prior=Independent(Normal(t.new_zeros(1), 1), 1)
)
fit = fit_inverse_map(target, t.new_tensor([[-1.0], [1.0]]))
history = noise.filter(problem, fit.estimate)
smoothed_mean, smoothed_covariance = kalman_smoother(history)
torch.testing.assert_close(history.log_likelihood, target.log_likelihood(fit.estimate))
```

- Use strictly increasing physical times and observed events [n] or
  [n, m] in time-major order. An explicit boolean mask selects readings.
  Every candidate is evaluated on the full grid. Missing components skip
  only their updates. Even a fully masked first row anchors the initial
  prior. The state propagates through all gaps.
- Provide a temporal.LinearStateSpace, e.g. from matern_state_space, or
  physics.PhysicalLinearDynamics for nonstationary dynamics. Both system
  and initial_moments can be functions of one physical theta. This allows
  inference of drift, diffusion or initial-condition parameters. Keep
  all tensor operations differentiable for gradient-based inference.
  An explicitly estimated initial value can use zero conditional variance.
  Reserve nonzero initial covariance for remaining uncertainty.
- The new multivariate_kalman_filter argument initial_moments is a
  [d] mean and [d, d] positive semidefinite covariance **at the first
  timestamp before any update**. Physical dynamics require this argument.
  A stationary system defaults to zero mean and P_inf. The separate scalar
  kalman_filter initial_state remains a filtered state from a strictly
  earlier chunk. Never feed a filtered state back into the same likelihood.
- Supply positive measurement variances as a scalar tensor, per channel
  or matching the event, even at missing entries. Optional noise_covariance
  adds a within-time positive semidefinite block [m, m] or [n, m, m].
  Use independent process and measurement disturbances. Conditional
  measurement errors are independent across times. Marginal readings
  share state uncertainty. The Gaussian innovation densities condition
  each reading on all available earlier ones, giving one joint log density.
  Parameter batches share one forward call and filter separately.
- Filtering and smoothing return state moments **conditional on theta**.
  Smoothing uses the whole trajectory. For parameter uncertainty, average
  conditional moments over parameter draws and include between-draw
  covariance. Smoothing requires solvable predictive state covariances.
  No hidden jitter is added.
- The existing [temporal GP](../../guide/temporal_forecasting.md) retains
  BoTorch posterior prediction. Fixed dense covariance, integrated GP
  uncertainty and non-Gaussian quadrature use the other InversePosterior
  paths. StateSpaceNoise rejects extra dense terms. It targets exact
  linear Gaussian inference and excludes robust working scores,
  approximate nonlinear assimilation and stochastic particle likelihoods.

## Multi-fidelity inversion

Keep the simulator fidelity outside the unknown parameter vector.
An evaluation at a cheaper setting informs the emulator through its
cross-covariance with the target. The inverse likelihood always compares
observations to the declared high-fidelity response. The following
small example keeps GP hyperparameters fixed. The forward calls at
different fidelities have the same assumed simulation variance.

```python
import torch
from botorch.models.cost import AffineFidelityCostModel
from torch.distributions import Independent, Normal

from robotorchan.acquisition import ExperimentalDesignCost
from robotorchan.inverse import (
    BoTorchForward,
    InversePosterior,
    InverseProblem,
    make_inverse_variance_reduction,
)
from robotorchan.models import SingleTaskMultiFidelityGP
from robotorchan.workflow import CostBudget

train = torch.tensor([[0, 1], [0.4, 0.25], [0.8, 1], [1, 0.25]], dtype=torch.double)
values = train[:, :1].square() + 0.6 * (1 - train[:, 1:])
model = SingleTaskMultiFidelityGP(
    train, values, torch.full_like(values, 0.001), data_fidelities=[1]
)
forward = BoTorchForward(model, target_fidelities={1: 1.0})
y = train.new_tensor([0.35])
problem = InverseProblem(
    parameter_dim=1,
    observed=y,
    forward=forward,
    bounds=train.new_tensor([[0], [1]]),
)
target = InversePosterior(
    problem=problem,
    prior=Independent(Normal(y, 0.4), 1),
    noise=train.new_tensor([[0.02]]),
    marginalize_surrogate=True,
)
ref = (torch.arange(64, dtype=y.dtype)[:, None] + 0.5) / 64
scores = target.log_likelihood(ref)
ivr = make_inverse_variance_reduction(target, ref, simulator_variance=0.001)
assert scores.shape == (64,) and (ivr.reference_points[:, 1] == 1).all()

# Compare individual actions, each with its own actual fidelity and cost.
cost = AffineFidelityCostModel(fidelity_weights={1: 4.0}, fixed_cost=1.0).to(y)
ledger = CostBudget(total=19, spent=cost(train).sum().item())
rate = ExperimentalDesignCost(ivr, lambda x: cost(x).sum((-1, -2)))
pool = train.new_tensor([[[0.5, 0.25]], [[0.5, 1]], [[0.7, 0.25]]])
feasible = rate.budget_constraint(ledger.remaining)(pool) >= 0
if feasible.any():
    affordable = pool[feasible]
    selected = affordable[rate(affordable).argmax()]
    ledger.reserve("next", cost(selected).sum().item())
```

- BoTorchForward uses BoTorch's project_to_target_fidelity to insert
  the fixed columns. Supply all other features in model order, either
  directly or via input_map. Use explicit target values in raw model
  coordinates. Indexing includes inserted fidelities, with negative
  indices allowed. The caller must match the model's fidelity columns,
  levels and units. In particular, level 1 is a convention for normalized
  continuous fidelities. Discrete hierarchical kernels may use other codes.
- For [functional outputs](#functional-inverse-problems) pass the same
  target_fidelities to make_functional_inverse_posterior. The response
  coordinate comes after the augmented design and is excluded from
  fidelity indexing. The target keeps the joint latent covariance at
  observed nodes. Training variance, measurement variance and independent
  discrepancy have their usual [integrated likelihood](#integrated-likelihoods)
  roles. Empirical posteriors from nonlinear transfer need separate
  integration and are outside the joint Gaussian path.
- [Posterior-weighted IVR](#posterior-weighted-simulation-design) evaluates
  prior and likelihood in physical parameter space. Only the GP reference
  rows are augmented. Candidates and pending rows must contain their
  actual fidelity. The scalar IVR criterion uses cross-fidelity covariance
  and a common variance for new simulations. Recompute the weights after
  updating the GP. A cheaper evaluation need not provide more reduction
  per cost. This greedy rule offers no guarantee of optimal allocation.
- The example wraps one-point decisions [batch, 1, d] in the existing
  ExperimentalDesignCost. IVR already divides joint gain by the number
  of new evaluations. For a batch of q actions divide that score by
  **average** cost per action to obtain gain per total cost. Check the
  budget against the **total** new cost. Use IVR's own pending conditioning
  when scoring pending designs. The finite-pool comparison divides each
  measurement_scores entry by the corresponding evaluate_cost directly.
  Charge initialization, reserve predicted cost and settle actual costs
  through [the existing ledger](../../optimization/multifidelity-cost-aware.md).
- The [physical fidelity components](../../guide/physics_multifidelity.md)
  already supply bias laws and autoregressive kernels. Calibration with
  hierarchical discrepancy, temporal scheduling, experimental information
  gain and native multi-fidelity knowledge gradient have separate roles.
  No acquisition, model family or workflow registration is needed here.

## High-dimensional identifiability

Call `inverse_identifiability(problem, theta, covariance=R)` at one
physical float32 or float64 vector. The problem applies its observation
operator and flattens retained entries. Supply a fixed positive definite
covariance over the **full measured event** or omit it for equal weights.
The same indices select both covariance axes before whitening. The
diagnostic never calls the prior or infers noise from a posterior.
For the local mean Jacobian J and retained R = LLᵀ, it factors L⁻¹J.
Use a differentiable forward model. Autograd rejects a disconnected
response, but cannot detect individual terms silently detached by a
callback. Check gradients against central differences where feasible.

The result is the existing `CalibrationIdentifiability`. For m retained
observations and d parameters the thin SVD returns min(m, d) rows of
right singular vectors. Rank counts singular values strictly above
`relative_tolerance` times the largest (default 1e-6). Conditioning is
infinite below full column rank. With m much smaller than d this avoids
the d by d completion, while still computing a dense m by d Jacobian.
For a full null-space basis use `physics.calibration_identifiability`
with its default full matrices. Its new `strict` option defaults to
false for compatibility. The inverse adapter enables it.

The following example estimates two field coefficients from two group
averages. It deliberately fixes all orthogonal components at zero.

```python
import torch
from torch.distributions import Independent, Normal

from robotorchan.functional import FunctionalBasis
from robotorchan.inverse import (
    InversePosterior,
    InverseProblem,
    fit_inverse_map,
    inverse_identifiability,
)

grid = torch.linspace(0, 1, 128, dtype=torch.double)
y = grid.new_tensor([0.2, -0.4])
noise = 0.01 * torch.eye(2, dtype=grid.dtype)


def measure(field):
    return field.unflatten(-1, (2, 64)).mean(-1)


full = InverseProblem(parameter_dim=128, observed=y, forward=measure)
local = inverse_identifiability(full, torch.zeros_like(grid), covariance=noise)
assert local.rank == 2
basis = FunctionalBasis(grid, local.right_singular_vectors[: local.rank].mT)
reduced = InverseProblem(
    parameter_dim=basis.output_dim,
    observed=y,
    forward=lambda z: measure(basis.inverse_transform(z)),
)
origin = grid.new_zeros(basis.output_dim)
target = InversePosterior(problem=reduced, prior=Independent(Normal(origin, 1.0), 1), noise=noise)
fit = fit_inverse_map(target, origin[None])
field_map = basis.inverse_transform(fit.estimate)
assert field_map.shape == grid.shape
```

- Declare prior and bounds in coefficient coordinates. A rectangular
  decoder is part of the simulator and cannot serve as a bijective
  posterior transform. Check decoded physical constraints separately.
  For a general vector use `center + z @ rows`. For a field, a fixed
  Fourier or spline basis works with the same decoder. A fitted PCA
  reducer instead captures variation in its training inputs. It has no
  access to the observation noise or local likelihood geometry.
- For a BoTorch model over fields, use
  `BoTorchForward(model, input_map=lambda z: basis.inverse_transform(z).unsqueeze(-2))`
  with event shape [1, outputs]. This keeps native latent covariance
  available for separate likelihood integration. The local diagnostic
  uses only the mean. A specified R can include justified independent
  discrepancy or emulator contributions frozen at the evaluation point.
  Derivatives of that covariance and the state-space innovation likelihood
  are outside this calculation.
- Check units and repeat across candidate modes. Signs and rotations
  within tied singular spaces are arbitrary. At rank zero there is no
  first-order basis to fit. A flat derivative can hide nonlinear effects.
  Full rank at a point cannot exclude distant modes. Compare multistart
  estimates, individual chains and alternative priors. The discarded
  directions can still carry prior uncertainty or depend on the retained
  ones. A local reduction changes the model and requires validation.

## Sequential inference and design

Use `GaussianInverseState` for static parameters with an unbatched
float32 or float64 MultivariateNormal belief and linear measurements
y = H(X) theta + e. The experimenter chooses X. The unknown theta
remains fixed between rounds. Subtract any known offset from y.
Start from the prior, or restore a posterior together with a frozenset
of **all** observation IDs already assimilated. Retain the state
returned by each successful update.

An update takes a finite [q, p] sensitivity matrix, [q] observations,
a positive definite [q, q] noise covariance R and one stable string ID
per scalar measurement. All tensors must share dtype and device.
Select measured rows and both covariance axes before updating.
Errors are centered Gaussian, independent of theta and independent
between updates. Correlated errors within a batch use the full R.
For errors shared across rounds, such as a common GP discrepancy,
jointly condition from the original prior or derive the correct
conditional observation model. Splitting a joint likelihood into
independent marginal calls generally overstates precision.

At each round, build the existing BoTorch parameter EIG acquisition
with the **current** parameter covariance P. It scores the expected
entropy reduction in nats, equivalently half the log determinant
ratio of P to its prospective posterior covariance. This is exact for
the linear Gaussian case and independent of the observed values.
The update also needs real data. It shares the physical Kalman
measurement step, with a Cholesky solve against H P Hᵀ + R and
the Joseph covariance update. No process dynamics or jitter is added.

```python
import torch
from torch.distributions import MultivariateNormal

from robotorchan.acquisition import ExperimentalDesignCost, qGaussianParameterInformationGain
from robotorchan.inverse import GaussianInverseState
from robotorchan.workflow import CostBudget

grid = torch.tensor([[[-1.0]], [[0.0]], [[1.0]]], dtype=torch.double)
prior = MultivariateNormal(grid.new_zeros(2), torch.eye(2, dtype=grid.dtype))
state = GaussianInverseState(prior)
budget = CostBudget(4)


def sensitivity(x):
    return torch.cat((torch.ones_like(x), x), -1)


def noise(x):
    return 0.25 * torch.eye(x.size(-2), dtype=x.dtype, device=x.device)


def cost(x):
    return (1 + x[..., 0].abs()).sum(-1)


# Simulated readings from an intercept and slope, with independent errors.
truth = grid.new_tensor([0.4, -0.2])
rng = torch.Generator().manual_seed(0)
for step in range(2):
    eig = qGaussianParameterInformationGain(state.posterior.covariance_matrix, sensitivity, noise)
    rate = ExperimentalDesignCost(eig, cost)
    feasible = grid[rate.budget_constraint(budget.remaining)(grid) >= 0]
    if not len(feasible):
        break
    x = feasible[rate(feasible).argmax()]
    key = f"sensor-{step}"
    charge = rate.batch_cost(x).item()
    budget.reserve(key, charge)
    y = sensitivity(x) @ truth + 0.5 * torch.randn(1, generator=rng, dtype=x.dtype)
    budget.settle(key, charge)
    state = state.update(sensitivity(x), y, noise(x), observation_ids=[key])

assert len(state.observation_ids) == 2
assert state.posterior.entropy() < prior.entropy()
```

- Scoring candidate or pending designs leaves the posterior unchanged.
  For asynchronous experiments put X_pending only on ExperimentalDesignCost.
  It scores joint information minus pending information and charges only the
  new batch. Reserve predicted cost before dispatch and settle actual cost
  on completion. Remove completed locations from pending, update once, then
  rebuild the acquisition. Rate is a greedy heuristic. The budget still
  needs a feasibility check.
- Measurement IDs survive settlement. Reuse of even one ID rejects the
  whole batch. Independent repeats at the same location need distinct IDs.
  Reassigning IDs to old data, branching from stale state or omitting IDs
  on restore bypasses this protection. The caller controls persistence
  and synchronization. Treat distribution tensors as immutable.
- For an InversePosterior using the updated Gaussian as its prior, supply
  **only fresh data** in the likelihood. A fresh fit to all observations
  must start from the original prior. Phase 6 tempering, Phase 9 emulator
  design and Phase 15 fidelity choices each keep the measured data fixed.
- For nonlinear calibration use make_calibration_information_gain with
  its frozen local approximation, or make_particle_calibration_information_gain
  and conditional hypothesis updates. Finite hypotheses already have
  update_hypothesis_log_weights and update_gaussian_hypothesis_log_weights.
  A nonlinear mean Jacobian alone does not give an exact Gaussian update.
  These existing paths retain their own observation bookkeeping.

## Discovery and workflow

Stage 0 version 1 uses the existing configuration allowlist. The public
discovery functions now also accept the following scientific kinds.
The analysis inventory includes the previously configured procedures
for calibration, UQ, sensitivity, assimilation and design. Discovery
of these kinds covers explicit configuration contracts only.

| Kind | Inverse types | Execution |
| --- | --- | --- |
| inverse_forward | LinearObservation, BoTorchForward | Construct a linear map or native posterior adapter |
| inverse_problem | InverseProblem | Bind data, simulator, optional observation operator, bounds and mask |
| inverse_posterior | InversePosterior | Bind prior, observation law and optional uncertainty terms |
| analysis | fit_inverse_least_squares, fit_inverse_map, inverse_identifiability | Deferred physical estimation and diagnostics |
| analysis | evaluate_surrogate | Deferred joint latent moments |
| analysis | sample_inverse_smc, sample_inverse_pyro, inverse_chain_diagnostics | Deferred inference and diagnostics |
| analysis | sample_rejection_abc, gaussian_synthetic_log_likelihood, fit_inverse_sbi | Deferred likelihood-free procedures |

Use list_components and describe_component for the declared name,
owner module, signature and execution route. Use configuration_schema
for the wire contract and configuration_parameter_audit to compare
parameters. Validation checks the descriptor and nested kinds without
executing Python code supplied as data. Build resolves fixed module
entries and caller-supplied references. An analysis returns a
functools.partial of the native procedure. Call it explicitly to run.
The following example needs no runtime references or fitted model.

```python
import json

import torch

from robotorchan.configuration import build_component, validate_config
from robotorchan.discovery import describe_component
from robotorchan.reproducibility import (
    configuration_digest,
    environment_provenance,
    reference_names,
)


def component(kind, name, **params):
    return dict(version=1, kind=kind, type=name, params=params)


problem = component(
    "inverse_problem",
    "InverseProblem",
    parameter_dim=1,
    observed=[1.0],
    forward=component("inverse_forward", "LinearObservation", matrix=[[1.0]]),
)
posterior = component(
    "inverse_posterior",
    "InversePosterior",
    problem=problem,
    prior=component("distribution", "MultivariateNormal", loc=[0.0], covariance_matrix=[[1.0]]),
    noise=[[0.25]],
)
request = component("analysis", "fit_inverse_map", posterior=posterior, starts=[[0.0]])
wire = json.dumps(validate_config(request), allow_nan=False)
restored = json.loads(wire)
info = describe_component("analysis", "fit_inverse_map")
record = dict(
    digest=configuration_digest(restored),
    references=reference_names(restored),
    environment=environment_provenance(),
)
assert info["metadata"]["deferred"] and not record["references"]
run = build_component(restored)
fit = run()
torch.testing.assert_close(fit.estimate, torch.tensor([0.8], dtype=torch.double))
```

### Compatibility and replay boundaries

- Numeric arrays use CPU float64. For float32, device-specific data,
  masked observations containing NaN and boolean masks, pass tensors by
  trusted reference. For example use `{"$ref": "mask"}` and supply
  `references={"mask": keep}`. Supply arbitrary simulators, maps,
  summaries, distances and bijective transforms by reference. Strings
  naming Python imports are invalid. Only bind trusted objects.
- A nested BoTorch model follows its own construction contract. To use a
  fitted GP, reference the model in BoTorchForward. Target fidelity keys
  in JSON are canonical nonnegative integer strings. Seeded configuration
  replay does not restore fitted weights, transforms or training data.
  evaluate_surrogate still requires a compatible BoTorchForward.
- InversePosterior accepts covariance arrays, nested distributions and
  references including StateSpaceNoise. Use a reference to a prepared
  InverseProblem or InversePosterior for specialized native setups.
  Shape, support, device and solver compatibility remain native checks.
  For example, physical MAP rejects a transformed posterior at execution.
- The method enums are hmc and nuts for sample_inverse_pyro,
  SNPE, SNLE and SNRE for fit_inverse_sbi. Discovery reports the
  optional_extra and runtime_package for those procedures and for
  inverse_chain_diagnostics. Resolving the callable does not import or
  verify its optional backend. Use inverse-sampling for Pyro or ArviZ
  Stats and inverse-sbi for sbi. Neural training requires CPU float32
  data and a compatible prior, so bind these by reference. A missing
  backend raises ImportError when invoked. No alternate method is selected.
- Record configuration_digest, reference_names and environment_provenance
  with the run. The package inventory includes pyro-ppl, arviz-stats and
  sbi with null for absent distributions. The digest covers the validated
  descriptor, including explicit seeds. Record the data, model and
  callback revisions separately. Reference contents, RNG state, posterior
  samples and fitted objects are outside save_configuration.
- Keep make_physical_calibration, make_functional_inverse_posterior and
  make_inverse_variance_reduction as native composition helpers. Pass
  their products through compatible existing contracts. GaussianInverseState
  and its consumed measurement IDs stay with the caller. A distribution
  reference alone cannot restore that history. Result dataclasses are
  execution outputs. None of these routes register a Study model,
  acquisition or optimizer. ProblemSpec and check_workflow_config
  continue to check BO component compatibility.

## Posterior visualization and benchmarks

Use [the visualization API](../../guide/visualization.md) on inference
outputs. Preparation returns the existing PlotData or FieldPlotData records.
Matplotlib axes and Plotly figures stay caller-owned. The new helpers
neither fit nor invoke a model and consume no random draws.

| Existing surface | Phase 19 use and boundary |
| --- | --- |
| Bayesian calibration and inverse MCMC | Reuse plot_calibration_trace and plot_parameter_posterior on CalibrationMCMCResult, including PyroSamplingResult. Keep inference coordinates. Use inverse_chain_diagnostics for rank diagnostics and plot_identifiability for the local spectrum. |
| ABC and neural SBI | Pass accepted draws or an equal-weight tensor in physical coordinates. prepare_parameter_pair_data keeps within-draw alignment, including when displaying multiple chains. Convert coordinates explicitly before comparing different inference routes. |
| Tempered SMC | Pass the whole result. The marginal CDF groups ties and the pair histogram sums final weights by cell, ignoring zero mass. Supply bins for particles. Field rows correspond to the second parameter. prepare_smc_ess_data uses the stage ESS before resampling and marks resampling events. |
| Physics, functional and temporal GP | Retain the existing prediction, curve and forecast displays for latent predictions. For prepare_posterior_predictive_data generate replicated observations through the same observation operator, discrepancy and joint noise model as the experiment. Use aligned observation coordinates and apply the observation mask consistently. |
| Bayesian design, UQ and sensitivity | Keep information gain, propagation and sensitivity displays separate. The predictive check uses empirical equal-tail intervals at each coordinate. It supplies no simultaneous band or out-of-sample validation. |

The ABC pilot reuses GaussianInverseState, sample_rejection_abc,
sample_inverse_smc, summarize_curves, compare_paired_bootstrap and
environment_provenance. The additional Gaussian-kernel metric lives in
robotorchan.benchmarks.inverse. Its bandwidth is fixed independently of the
two scored ensembles. Pair distances have quadratic storage. The signed
estimate assumes independent draws within and between ensembles.

The [protocol](benchmark-plan.md#phase-19-visualization-and-likelihood-free-artifacts)
uses the existing pilot convention of JSON Lines, summary and provenance.
There is no BO objective trajectory to persist as an EmpiricalComparisonReport.
Read the ordered metrics key before interpreting vectors in summary.json.
Raw rows record simulator and remaining ABC time separately. Ranks refer
to a distinct set of prior-predictive problems. Missing ranks indicate
insufficient accepted draws. Interpret coverage conditional on completion.
