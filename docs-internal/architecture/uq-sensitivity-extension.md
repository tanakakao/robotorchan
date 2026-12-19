# Uncertainty quantification and sensitivity analysis: development plan

Phase 1 design baseline, 2026-12-19. This is a plan, not a capability claim.

## Scope and existing ownership

Keep the BoTorch-first architecture. Add independent analysis functions inside
robotorchan, not a new distribution package or model hierarchy. Native
BoTorch Model and Posterior objects and tensor callables are the initial inputs.
No mandatory factory, mixin, wrapper, private API or monkey patch.

Reviewed main README, pyproject, architecture, uncertainty/scenarios.py,
physics/calibration.py and the input perturbation contract. Code-search
snapshot: 1af82e16264f1ff1e17e27d6d7a83bdf21c63c58. Search is not an exhaustive
inventory; verify further overlap at each implementation phase.

| Existing owner | Reuse / boundary |
| --- | --- |
| uncertainty.scenarios | GaussianPerturbation, UniformPerturbation, CorrelatedGaussianPerturbation, EmpiricalScenarios; conditional scenarios around nominal inputs, not unconditional joint laws |
| models.uncertain | training input uncertainty; do not reinterpret as deployment variation |
| BoTorch Model / Posterior / Sampler | native prediction, joint draws, observation noise where supported |
| BoTorch InputPerturbation / risk measures | keep robust BO scenario semantics and avoid double perturbation |
| physics.calibration | calibration_predictive_moments, sample_calibration_prediction, prior/posterior sensitivity and identifiability; preserve existing contracts |
| physics derivative models | derivative observations and predictive derivatives, not duplicate GP classes |
| temporal / physics dynamics | existing pathwise temporal propagation; connect via explicit quantities of interest |
| classification calibration | preserve probability and conformal semantics |
| acquisition.active_learning.parameter_design | parameter information and Jacobian-based design; reuse where mathematically appropriate |

The existing uncertainty namespace already owns perturbation scenarios. Retain
its public imports unchanged. Prefer extending it for shared input-law helpers
if needed; use uq and sensitivity as distinct analysis entry points only when
their stable responsibilities justify them. Avoid a second scenario framework.

## Proposed public contracts (not implemented)

```python
result = propagate_uncertainty(model, input_distribution, n_samples=4096)
indices = sobol_indices(model, input_distribution, n_samples=4096)
```

- Accept native torch distributions or explicit joint sample tensors where
  appropriate; document event dimensions and independent marginal sampling.
  Do not infer a probability law from search bounds or training data.
- Inputs in original coordinates. Protect categorical, task, fidelity and
  context coordinates; no implicit continuous perturbation of discrete values.
- Initially support unbatched scalar outputs and explicit output selection.
  Extend to multi-output, batched and structured posteriors only with tests.
- Deterministic callables accept [n, d] and return [n] or [n, 1].
  BoTorch models use posterior; no hidden training, device moves or mutation.
- Distinguish conditional mean, latent response and noisy observation targets.
  Reject unsupported observation noise semantics rather than silently fallback.
- Total variance = variance over X of conditional mean plus expected
  conditional variance, under the specified input law. Conditional variance
  is not universally pure epistemic uncertainty. Separate noise only when
  supported and defined. Predictive quantiles are not confidence intervals.
- Joint function draws across the entire sensitivity design, including
  pick-freeze matrices; independent draws at each point invalidate pathwise
  sensitivity inference. Chunking must preserve joint semantics or fail
  explicitly. Report MC error separately from posterior credible intervals.
- Classical Sobol indices require independent inputs and nonzero output
  variance. Reject dependent inputs; use dependence-aware measures separately.
  Do not clip finite-sample estimates silently. Report sample counts and seeds.
- Reproducibility: explicit random streams, dtype/device, no global RNG
  mutation where practical. Validate finite values, shapes and assumptions.
- Model-specific analytic acceleration is optional and must match reference
  estimates; explicit unsupported method errors. No convenience model methods
  until demonstrated need.

## Roadmap and phase gates

Each phase should be one coherent PR where practical; do not split merely by
file. Add executable tests, theory/guide and notebooks as capabilities land.

| Phase | Work and acceptance evidence |
| --- | --- |
| 1 | Existing ownership, external references, contracts and roadmap (this document) |
| 2 | Input laws and MC/QMC propagation; deterministic and native GP paths; linear Gaussian analytic mean/variance; correlated samples; seed and shape tests |
| 3 | GP predictive uncertainty decomposition and quantiles; latent/noisy distinction, known Gaussian moments, fixed input limits |
| 4 | Local derivatives and DGSM; analytic linear/quadratic functions; finite difference comparison and raw-coordinate gradients |
| 5 | Sobol first/total and Morris; additive analytic, interaction and Ishigami tests; independent-input and zero variance guards; SALib comparison |
| 6 | Posterior sensitivity distributions; coherent joint draws, analytic or simulated GP checks, separate numerical error and posterior uncertainty |
| 7 | Dependence-aware Shapley effects and distribution-based PAWN/HSIC; correlated Gaussian reference, estimator assumptions and uncertainty |
| 8 | Advanced propagation and integration; quadrature and supported analytic GP cases, PCE via justified optional integration; compare cost and accuracy |
| 9 | Threshold probabilities and rare events; MC confidence bounds, importance weights and effective sample size; normal tail reference; subset simulation only with validation |
| 10 | Multi-output, mixed, multi-fidelity and structured/temporal/physics models; explicit quantity of interest, protected coordinates and capability tests |
| 11 | Active learning targeted at integral, risk or sensitivity uncertainty; compare with variance and random baselines under matched budgets |
| 12 | Robust/chance-constrained BO integration; reuse native objectives and perturbation contract; validate risk semantics and optimization behavior |
| 13 | Consolidate documentation, public API, notebooks, cross-library and multi-seed benchmarks; packaging and regression tests |

Do not implement general inverse inference, reliability workflows or control
in this project. These belong to existing physics calibration or future
specialized packages. Do not promise every model-method cross product.
Advanced algorithms may be deferred with an evidence-based rationale.

## Reference strategy

- BoTorch posterior, model and sampler public API:
  https://botorch.org/docs/posteriors
  https://botorch.readthedocs.io/en/stable/models.html
  https://botorch.readthedocs.io/en/stable/sampling.html
  Check installed 0.18.x signatures before implementation.
- SALib: https://salib.readthedocs.io/en/stable/api.html
  Reference Sobol, Morris and PAWN; optional benchmark dependency only.
- OpenTURNS: https://openturns.github.io/openturns/latest/theory/reliability_sensitivity/reliability_sensitivity.html
  Reference reliability and dependent-input sensitivity.
- Sobol (2001), global sensitivity indices; Jansen (1999), analysis of variance
  designs; Morris (1991), factorial sampling plans; Saltelli et al. (2010),
  variance-based sensitivity analysis; Oakley and O'Hagan (2004), probabilistic
  sensitivity analysis. Verify primary sources and estimator definitions before
  implementing the corresponding method.

## Completion and limitations

Phase 1 adds engineering documentation only. No runtime behavior, dependency,
model exports or CI configuration changes. Later phases must demonstrate
numerical accuracy, memory/scaling limits, shape handling, reproducible
benchmarks and supported model families. No accuracy or coverage certification
is implied by this plan.

## Phase 2 implementation

The public analysis entry point is `robotorchan.uq`. No model subclass,
factory or new distribution hierarchy is required.

```python
import torch
from torch.distributions import MultivariateNormal

from robotorchan.uq import propagate_uncertainty

mean = torch.tensor([1.0, 2.0], dtype=torch.double)
covariance = torch.tensor([[2.0, 0.7], [0.7, 1.0]], dtype=torch.double)
law = MultivariateNormal(mean, covariance)
weights = torch.tensor([2.0, -1.0], dtype=torch.double)
result = propagate_uncertainty(lambda x: x @ weights, law, seed=19)
print(result.mean, result.variance)
```

For this linear response, the exact mean is zero and variance is 6.2.
A fitted native BoTorch model or robotorchan model may replace the callable.
Phase 2 computes the variance of the posterior mean across uncertain inputs,
not the total predictive variance. Phase 3 will address conditional variance
and predictive quantiles. The caller controls input coordinates, dtype and
device. Do not combine explicit uncertain-input draws with an already active
deployment perturbation transform unless its semantics are explicitly intended.

Supported probability laws are scalar Normal and Uniform marginals,
independent vectors of those marginals, sequences of scalar marginals, and
unbatched MultivariateNormal. Explicit joint sample tensors are also accepted
without resampling; they are equally weighted. QMC uses scrambled Sobol points
and requires a power-of-two sample count. MC uses uniform random points and
inverse transforms; explicit seeds isolate the random stream. Normal inverse
transforms use finite probability clipping at machine epsilon. Returned
variance is the empirical second central moment, not an unbiased estimate.
The GP path evaluates posterior means in chunks; it does not sample joint
functions. Batched or structured posterior support is not claimed.

The tests exercise correlated Gaussian analytic moments, reproducible sampling,
native BoTorch posterior means, explicit scenarios, output selection and
invalid inputs. CI evidence is required before closing the phase.

## Phase 3 implementation

The Phase 2 entry point retains its default posterior-mean behavior.
Use an evaluation-mode fitted model and request predictive uncertainty explicitly:

```python
result = propagate_uncertainty(
    model,
    law,
    seed=19,
    include_model_uncertainty=True,
    observation_noise=False,
    quantile_levels=[0.025, 0.5, 0.975],
)
print(result.input_variance, result.conditional_variance, result.variance)
print(result.quantiles)
```

For a randomly drawn input X independent of the model posterior conditional on
the fitted data, the law of total variance gives

- input variance: Var_X(E[Y | X, D]);
- conditional variance: E_X(Var[Y | X, D]);
- total variance: their sum.

With observation_noise=False, Y denotes the latent response exposed by the
model's posterior. With observation_noise=True, the native model's observation
posterior is requested. Conditional variance must not be universally labeled
epistemic or aleatoric. Observation variance is not separately inferred by
subtracting two arbitrary posterior variances. The caller must use a model
that supports the requested observation semantics.

For predictive quantiles, each input is a separate q=1 t-batch. The
equally weighted mixture of Gaussian marginals is inverted by bisection,
including degenerate point masses. Only native GPyTorchPosterior is accepted
for predictive quantiles; other posterior families require their own validated
distribution semantics. This is a marginal predictive distribution for one
random input, not a joint function draw, confidence interval or simultaneous
band. Quantile levels must lie strictly between zero and one. Without model
uncertainty, empirical quantiles use torch.quantile's linear interpolation.
Input integration still has finite MC/QMC error. No extra posterior random
draws are required. The scalar response and unbatched scope remain unchanged.

The tests compare total variance with the native posterior moments, check
latent and noisy modes, recover single Gaussian quantiles at fixed inputs,
and check nontrivial Gaussian mixtures, point masses and invalid options.
CI evidence is required before closing this phase.

## Phase 4 implementation

Local sensitivity and derivative-based global sensitivity measures (DGSM)
are available through the independent `robotorchan.sensitivity` namespace.
The existing input-law sampling implementation is reused.

```python
from robotorchan.sensitivity import dgsm, local_sensitivity

# model is a fitted, evaluation-mode BoTorch model or pointwise callable.
gradient = local_sensitivity(model, X, dims=[0, 1])
result = dgsm(model, law, dims=[0, 1], n_samples=4096, seed=19)
print(result.indices)
```

Local sensitivity is the derivative of the scalar response (posterior mean for
BoTorch models) in original coordinates. Autograd differentiates through
model-owned transforms; the caller must exclude categorical, task, fidelity
and other structural coordinates using dims. Central finite differences
are an explicit alternative, with caller-supplied absolute step in raw units.
The caller is responsible for keeping both perturbations within the valid
domain. No automatic clipping is performed.

The autograd path uses the gradient of the sum of pointwise responses;
this equals the collection of per-row gradients only when responses do not
depend on other input rows. Callables must be deterministic, row-independent,
and differentiable. Disconnected or detached responses are rejected rather
than silently reported as zero. Parameter gradients are not accumulated.
The native posterior path uses q=1 t-batches and requires scalar output
selection and no additional model batch dimensions.

DGSM estimates the expectation of each squared partial derivative using
MC/QMC or equally weighted explicit joint input samples. Correlated inputs
are allowed, but indices are dimensional and are not normalized variance
contributions, causal effects or Sobol indices. In particular, no Sobol
upper bound is asserted without the required independent input laws and
Poincare constants. Posterior uncertainty of derivatives is outside this
phase.

Reference: Sobol and Kucherenko (2009), Derivative based global sensitivity
measures and their link with global sensitivity indices, Mathematics and
Computers in Simulation 79(10), 3009-3017.

Tests include quadratic derivatives, normal-input analytic DGSM, explicit
scenarios, output selection, input normalization and raw-coordinate GP
finite difference agreement, and invalid arguments. CI verification is
required before claiming completion.

## Phase 5 implementation

The independent sensitivity namespace now exposes variance-based Sobol
indices and Morris elementary effects, using the existing pointwise scalar
response evaluator. No model subclass or required external library is added.

```python
from robotorchan.sensitivity import morris_indices, sobol_indices

sobol = sobol_indices(model, law, n_samples=4096, seed=19)
morris = morris_indices(model, bounds, n_trajectories=32, seed=19)
print(sobol.first_order, sobol.total_order)
print(morris.mu, morris.mu_star, morris.sigma)
```

Sobol analysis assumes mutually independent inputs with scalar Normal or
Uniform marginals (including a native Independent vector). Multivariate
normal and unspecified empirical joint laws are not supported by this API.
The QMC design uses one scrambled 2d-dimensional Sobol net, split into
matrices A and B. For each coordinate i, C_i is A with column i from B.
The first-order estimator is the centered Saltelli estimator
E[(f(B)-center)(f(C_i)-f(A))]/V; the total-effect estimator is the Jansen
estimator E[(f(C_i)-f(A))^2]/(2V). V is the pooled population variance
of f(A), f(B). Centering reduces sensitivity to a constant response offset.
The response evaluation count is N(d+2). Constant responses are rejected.
Finite-sample estimates are not clipped or renormalized.

Morris uses randomized one-at-a-time grid trajectories on [0,1]^d, mapped
to finite increasing raw bounds. The level count p is even and at least
four, and the normalized step is p/(2(p-1)). Each trajectory changes
every coordinate exactly once, in random order and direction. The reported
elementary effects are signed differences divided by the signed normalized
step, so a linear physical slope is multiplied by the physical range.
Mu is the signed mean, mu_star the mean absolute effect and sigma the
sample standard deviation. The evaluation count is r(d+1).
This is a screening method, not a variance decomposition; the dispersion
can reflect nonlinearity or interactions and does not distinguish them.

Both methods target the posterior mean for a BoTorch model and accept
deterministic pointwise callables. They do not estimate sensitivity
uncertainty from joint posterior paths; that belongs to Phase 6.
Continuous input coordinates only are covered here; discrete or structural
coordinates should be fixed by a caller-supplied pointwise response function.
The caller is responsible for physically valid input laws and bounds.

Analytic checks cover additive functions, pure interactions, Ishigami,
linear Morris effects in physical ranges, reproducible trajectories and
native GP evaluation. A cross-library SALib comparison remains to be
executed; no numerical agreement with SALib is claimed yet.

References: Saltelli et al. (2010), Variance based sensitivity analysis of
model output. Design and estimator for the total sensitivity index,
Computer Physics Communications 181, 259-270; Jansen (1999),
Analysis of variance designs for model output, Computer Physics
Communications 117, 35-43; Morris (1991), Factorial sampling plans for
preliminary computational experiments, Technometrics 33, 161-174.

## Phase 6 implementation

Use the fitted model directly, without a wrapper or a new model class:

```python
from robotorchan.sensitivity import posterior_sobol_indices

result = posterior_sobol_indices(model, law, n_samples=64, n_paths=128, n_replicates=4, seed=19)
print(result.total_order_mean, result.total_order_interval)
print(result.total_order_integration_se.mean(dim=0))
print(result.total_order_posterior_mc_se)
```

For each independently randomized MC or scrambled QMC replicate, construct
A, B and all pick-freeze matrices. Concatenate the designs and deduplicate
identical points before requesting one latent joint posterior with q inputs,
not independent marginal posteriors with q=1. The draw at a repeated input is
shared within each path. Native posterior sampling preserves the dependence
structure exposed by the model, including any backend-specific numerical
approximation. Evaluation is not chunked because independent chunk samples
would change the target function distribution.

For each posterior path, compute the Phase 5 first-order and total-effect
estimators on every replicate. Report the mean across replicates as that
path's estimate. The posterior mean, sample standard deviation and empirical
equal-tailed credible interval summarize these path estimates. The within-path
integration standard error is the sample standard deviation across randomized
designs divided by the square root of the replicate count. A separate posterior
MC standard error (conditional on the designs) quantifies finite path count
for the posterior mean. Neither is a guarantee of interval coverage.

The credible interval is approximate and may still include finite-design
integration error and estimator bias. The integration SE estimates randomized
design variability, not bias, and does not remove that variability from the
posterior variance. Increase sample count and replicate count to check
convergence; increase path count to stabilize empirical quantiles. No clipping
or silent removal of zero-variance paths is performed.

The reference implementation is limited to independent continuous inputs,
unbatched joint model responses, and latent, not noisy, predictions. For
multi-output models, draw the full joint posterior and select the requested
output from the samples, avoiding backend-specific single-output subsetting.
Use float32 or float64 input laws; seeded CPU and CUDA calls isolate the
corresponding RNG states. The conservative max_joint_points guard defaults
to 2048 and counts all design rows before deduplication times the number of
model outputs. Joint posterior work can scale quadratically in storage and
cubically in factorization; the guard is not an absolute memory guarantee.
A model-specific scalable path sampler may be considered in a later phase,
but must retain coherent function draws across the full design.

Tests cover a simulated linear GP whose per-path indices are squared linear
coefficients divided by their squared sum, inactive-coordinate invariance,
separation of integration and posterior variability, native multi-output GP
selection, seed isolation and invalid inputs. CI verification and convergence
benchmarks are required before claiming numerical validation; the Phase 5
SALib comparison remains deferred.

## Phase 7 implementation

Use the same fitted model or pointwise callable as in previous phases:

```python
from robotorchan.sensitivity import hsic_indices, pawn_indices, shapley_effects

shapley = shapley_effects(model, law, seed=19)
pawn = pawn_indices(model, law, seed=19)
hsic = hsic_indices(model, law, seed=19)
print(shapley.effects, pawn.median, hsic.normalized)
```

Shapley effects allocate the output variance using the coalition game
c(S) = Var(E[Y | X_S]) / Var(Y). The conditional pick-freeze estimator
draws two inputs with shared X_S and independent remaining coordinates
conditional on X_S, so c(S) = 1 - E[(Y-Y')^2]/(2 Var(Y)). The reference
implementation enumerates every subset, with c(empty)=0 and c(full)=1.
The sample variance pools two independent MC or jointly scrambled QMC
input blocks. Gaussian conditionals are sampled by factoring the covariance
in coalition order and using the trailing Cholesky block. For independent
Normal/Uniform laws, coordinate replacement implements the same conditionals.

All coalition values are available in binary mask order. Normalized Shapley
effects sum to one by construction; finite-sample estimates can be negative
and are not clipped. This allocation includes predictive association through
correlation, not just direct functional effects. For example, with two
standard normal inputs of correlation rho and Y=X_1, the exact shares are
1-rho^2/2 and rho^2/2. It is not a causal or interventional Shapley analysis.
Only unbatched positive-definite multivariate Gaussian and independent
scalar Normal/Uniform laws are supported. Exact subset enumeration requires
N * 2^d evaluations; max_evaluations guards the design size. This implementation
does not approximate coalitions by random permutations.

PAWN uses empirical quantile conditioning bins and the maximum difference
between conditional and unconditional empirical output CDFs. Median,
mean, minimum, maximum and population standard deviation summarize the
occupied-bin KS distances. Identical input values remain together. Occupied
bin counts and distances are returned compacted in ascending bin order;
missing slots are zero counts and NaN distances. HSIC uses centered Gaussian
RBF kernel matrices with median positive pairwise distance bandwidth. The
biased estimator is their Frobenius inner product divided by N^2;
the normalized estimator divides by the product of the two Frobenius norms.
Constant input coordinates have zero, while a constant response makes
normalized HSIC undefined and is rejected. HSIC has quadratic memory and
time in sample count, with max_samples as a conservative guard.

Both PAWN and HSIC accept explicit joint input tensors without resampling
or an input law supported by sample_inputs. They quantify marginal
statistical association and can assign importance to correlated proxies.
They are neither variance shares nor causality tests. All three functions
target a model's posterior mean in this phase. PAWN dispersion across bins
is not estimation uncertainty. Use independently randomized seeds, larger
sample counts and sensitivity to bin count/kernel choice to assess numerical
stability; no confidence intervals, kernel independence-test p-values or
posterior path uncertainty are provided by these APIs yet.

Tests include the analytic two-variable correlated Gaussian example,
a three-variable linear Gaussian conditional variance reference,
an independent interaction, nonlinear relevance, tied empirical values,
constant coordinates, output selection, native GP and budget guards.
Cross-library agreement and convergence benchmarks remain unverified.

References:
- Song, Nelson and Staum (2016), Shapley Effects for Global Sensitivity
  Analysis: Theory and Computation, doi:10.1137/15M1048070.
- Pianosi and Wagener (2015), A simple and efficient method for global
  sensitivity analysis based on cumulative distribution functions,
  doi:10.1016/j.envsoft.2015.01.004.
- Da Veiga (2015), Global sensitivity analysis with dependence measures,
  doi:10.1080/00949655.2014.945932.

## Phase 8 implementation

Weighted explicit scenarios extend the existing propagation contract without
changing its unweighted behavior. Weights are nonnegative and normalized to
one; weighted means, total variance decomposition and conditional Gaussian
mixture quantiles use those weights. Deterministic weighted quantiles use an
inverse empirical CDF rather than the old unweighted interpolation convention.

```python
from robotorchan.uq import polynomial_chaos, quadrature_propagate, quadrature_rule

rule = quadrature_rule(law, order=8)
result = quadrature_propagate(model, law, order=8, include_model_uncertainty=True)
pce = polynomial_chaos(model, law, degree=3)
print(result.mean, result.variance, pce.mean, pce.variance)
print(pce.predict(rule.inputs))
```

Gauss-Hermite (standard-normal probability measure) and Gauss-Legendre
(Uniform(-1,1)) nodes and normalized weights are generated by the symmetric
Jacobi eigensystem (Golub-Welsch). The tensor-product rule integrates
coordinatewise polynomials through degree 2*order-1 in exact arithmetic.
Independent Normal/Uniform marginals and correlated multivariate normals
are mapped to raw coordinates; the Gaussian map uses the law's Cholesky
factor. Node count grows as order**d, limited by max_nodes. For nonpolynomial
responses, increase order to assess convergence. Discrete weighted CDF
quantiles need not converge as quickly as smooth moments.

Polynomial chaos projects a deterministic response or a model posterior
mean onto total-degree orthonormal Hermite and Legendre products. Default
quadrature order is at least degree+1. The constant coefficient equals the
expansion mean and the sum of squared nonconstant coefficients equals its
variance. The expansion exposes prediction at raw inputs, coefficients,
multi-indices and weighted in-design residual. This residual is not a
held-out error estimate; evaluate separate validation points for nonpolynomial
responses. Correlated Gaussian inputs use independent whitened coordinates,
so coefficients do not imply physical-coordinate Sobol shares. max_terms
and max_nodes bound costs. No external PCE dependency is necessary.

For a narrower, analytic model contract:

```python
from botorch.models import SingleTaskGP
from gpytorch.kernels import RBFKernel

from robotorchan.uq import analytic_gp_propagate

gp = SingleTaskGP(train_X, train_Y, covar_module=RBFKernel(), outcome_transform=None)
gp.eval()
moments = analytic_gp_propagate(gp, gaussian_law)
print(moments.mean, moments.input_variance, moments.conditional_variance)
```

Fit the model before using it in practice. The closed-form method supports
unbatched native scalar SingleTaskGP with RBF or scaled RBF covariance,
constant/zero mean, homoscedastic Gaussian likelihood and no transforms.
Let K be the training covariance plus observation noise, alpha the solution
of K alpha = y - constant, q = E[k(X, train)] and Q = E[k k^T].
With Gaussian X, these kernel moments follow from Gaussian integration.
The mean is constant + q^T alpha, input variance is alpha^T Q alpha minus
(q^T alpha)^2, and integrated latent conditional variance is outputscale
minus trace(K^-1 Q). Optional observation noise adds the likelihood variance.
All linear algebra uses public parameters, double precision and Cholesky
solves; materially negative variances are rejected and tiny roundoff negatives
are clamped to zero. max_train_points bounds the training matrix design.
Analytic quantiles and arbitrary GP kernels/transforms are not supported;
use quadrature or sample-based propagation instead.

Regression tests compare weighted scenarios, analytic mixed polynomial
moments, equal-budget MC against quadrature, correlated Gaussian moments,
PCE predictions and analytic RBF-GP moments against high-order quadrature.
Only syntax checks have run locally; runtime accuracy, wall-time comparisons
and cross-library convergence benchmarks await CI or a later benchmark phase.

Reference: Deisenroth, Huber and Hanebeck (2009), Analytic Moment-based
Gaussian Process Filtering, ICML; Gaussian quadrature uses the classic
Golub-Welsch Jacobi-matrix construction.

## Phase 9 implementation

```python
from robotorchan.uq import threshold_probability

risk = threshold_probability(model, law, threshold=10.0, seed=19)
print(risk.probability, risk.confidence_interval)
```

Strict upper or lower threshold events use iid Monte Carlo input draws.
For a Gaussian predictive posterior, predictive=True integrates the
conditional tail probability instead of sampling binary observations.
The interval describes input integration error, not posterior uncertainty
about the failure probability. Binary MC uses a Wilson interval; other
estimates use an approximate normal interval. Zero-event importance
samples return an uninformative interval, not proof of safety.

An explicit Gaussian proposal enables ordinary importance sampling:
the estimate is the mean of event values multiplied by target/proposal
density ratios. It is not self-normalized or clipped. The proposal must
cover the target; finite variance and adequate tail coverage are the
caller's responsibility. ESS measures weight concentration, not event
coverage or interval validity. A poor proposal can yield estimates above
one or misleadingly small standard errors. No automatic proposal fitting
or subset simulation is included. Gaussian predictive risk is marginal
risk for one random input, not simultaneous or trajectory failure risk.

Tests cover a standard normal tail, zero-event MC, a shifted Gaussian
proposal for a four-standard-deviation tail, and native GP predictive
complementarity. Runtime verification and multi-seed benchmarks remain
required.

## Phase 10 implementation

Use existing explicit scenario support for structured inputs. The new
assemble_inputs helper inserts fixed coordinates into sampled columns,
requiring an explicit partition of the model input dimensions.

```python
from robotorchan.uq import assemble_inputs, propagate_uncertainty, sample_inputs
from robotorchan.sensitivity import dgsm

samples = sample_inputs(law, seed=42)
X = assemble_inputs(samples, variable_dims=[0, 2], fixed={1: 1.0})
result = propagate_uncertainty(model, X, output_index=0, include_model_uncertainty=True)
derivatives = dgsm(model, X, dims=[0, 2], output_index=0)
```

Fixed coordinates may represent categorical codes, target fidelity, time
or spatial coordinates. Explicit joint scenarios may also contain varying
discrete codes supplied by the caller. No continuous perturbation of
categorical codes is inferred. Select a scalar output explicitly for
multi-output models; use a deterministic callable for a derived scalar
quantity when only mean-response analysis is required. Do not interpret
a callable's output as a predictive distribution.

Native MixedSingleTaskGP, SingleTaskMultiFidelityGP, multi-output
SingleTaskGP and a GP with a custom linear mean are covered by capability
tests against direct posterior moments. A deterministic time-slice test
checks coordinate assembly; this is not validation of joint trajectory
uncertainty or every temporal/physics model. Local derivatives and DGSM
must explicitly exclude discrete coordinates. PAWN and HSIC accept
explicit scenarios, but Sobol and Shapley retain their existing law
restrictions. For conditional mean sensitivity on reduced continuous
coordinates, a callable may assemble the full input and evaluate the
native posterior mean. This does not preserve joint posterior sampling.

No new model classes, implicit category encoding, fidelity inference,
or trajectory-level risk semantics are introduced. Runtime CI and
broader specialized model capability tests remain necessary.

## Phase 11 implementation

FunctionalVarianceReduction is a native BoTorch acquisition for q=1.
For a fixed linear functional L = sum_i w_i f(z_i), the expected
Gaussian posterior variance reduction at x is
Cov(L, f(x))^2 / Var(y(x)), where y includes observation noise.
Use integration weights for an expected response. The acquisition
uses the joint latent posterior and noisy candidate posterior.

For nonlinear targets, freeze first-order coefficients at the current
posterior mean and recompute after each observation. The risk helper
differentiates a probit-smoothed upper threshold functional, not the
exact discontinuous failure probability. The Sobol helper differentiates
the centered first-order pick-freeze estimator for a single coordinate;
concatenate A, B and the corresponding mixed design in that order.
Neither approximation guarantees reduction of the true nonlinear
posterior uncertainty. The covariance calculation is dense and intended
for modest integration designs. Scalar Gaussian models only; q-batch
and multi-output extensions are not included.

Tests compare scores to direct Gaussian covariance calculations,
check gradients, and compare the best finite candidate score with
variance-based selection and the mean score of uniform random selection.
This is a one-step linear-functional comparison, not a multi-seed
closed-loop benchmark. Matched-budget nonlinear risk and Sobol
experiments remain outstanding.

## Phase 12 implementation

Reuse existing Expectation, MeanVariance, VaR, CVaR and WorstCase
aggregations and the uncertainty.scenarios perturbation contract.
ChanceConstraint adds a scenario feasibility residual: empirical
strict threshold violation fraction minus the allowed probability.
Nonpositive residuals are feasible. A positive temperature replaces
the indicator with a logistic approximation for gradient optimization.

For a native MC acquisition with q=1, use BoTorch InputPerturbation
with fixed offsets, aggregate the expanded scenario axis in a
GenericMCObjective, and return a singleton decision axis from both
objective and constraint. Use the same scenario design for every
candidate. Do not perturb categorical or fidelity coordinates unless
their uncertainty is explicitly modeled. The integration test uses
UniformPerturbation to generate fixed offsets and native qEI.

The residual is conditional on each posterior draw. Applying BoTorch
MC feasibility weighting therefore differs from constraining the
marginal predictive failure probability computed by threshold_probability.
The smooth residual is not a certified probability bound. Validate
recommended designs with independent scenarios and report sampling
uncertainty before deployment. Existing CVaR uses its original
empirical threshold convention; this phase does not change it.
General q-batch scenario grouping and closed-loop benchmark validation
are deferred. No new dependencies or optimization framework.

## Phase 13 validation

The public entry points remain robotorchan.uq, robotorchan.sensitivity,
robotorchan.objectives and robotorchan.uncertainty. No additional
runtime dependencies or factory layers are required.

The regression suite adds three seeded analytical linear-response
comparisons (MC/QMC moments, quadrature, Sobol and normal-tail risk),
a deterministic robust design selection with independent MC validation,
and three matched-budget integral-learning runs comparing functional,
variance and random selection. These runs check numerical validity,
not universal performance superiority. Notebooks 101–103 demonstrate synthetic manufacturing responses,
sensitivity, targeted learning and independent risk validation.

Outstanding evidence before a full validation claim:

- Direct SALib comparison and measured runtime/convergence tables.
- Posterior sensitivity coverage and rare-event proposal robustness.
- Specialized temporal and physics model capability tests.
- Matched-budget nonlinear risk and Sobol learning benchmarks.
- General q-batch robust acquisition and closed-loop chance BO.
- Execution of the new notebook and installed-wheel smoke checks.

These are explicit validation or capability limitations, not completed
experiments. CI results must be checked before accepting the regression
suite. The initial implementation does not certify industrial safety.

## Phases 14–18 validation follow-up

The Phase 13 list above records the requirements at that milestone. The
following evidence addresses them within the scope of the reference cases.

- Phase 14: three-seed Ishigami comparison with SALib and convergence of
  propagation methods. See [reference results](../../benchmarks/uq/reference-results.json).
  The SALib wall time includes bootstrap intervals and is not a like-for-like
  performance comparison.
- Phase 15: 32-seed Gaussian tail probability comparison and 16-seed analytical
  posterior sensitivity comparison with increasing integration size. See
  [reliability results](../../benchmarks/uq/reliability-results.json).
  Posterior mass in a computed interval is not frequentist coverage.
- Phase 16: eight-seed matched-budget risk and Sobol active learning and
  chance-constrained BO experiments. See
  [sequential results](../../benchmarks/uq/sequential-results.json).
  A q=2 scenario-grouped objective is tested; native constraints are validated
  for q=1 only. The experiments do not establish safe exploration.
- Phase 17: capability tests for temporal, state-space, physics-informed,
  mixed and multifidelity models, including marginal versus joint trajectory
  variance.
- Phase 18: applied synthetic examples in Notebooks 101–103, expanded
  theory and guides, and public UQ/sensitivity checks in the existing
  installed-package smoke script. Final acceptance requires successful
  CI on the completed Phase 18 revision, including notebook execution and
  the updated installed-package checks.

The initial implementation and scoped reference validation do not imply
universal accuracy or industrial certification. Further research includes
general non-Gaussian dependent-input sensitivity, scalability of joint
posterior sampling and Shapley subset enumeration, adaptive rare-event
proposal design, sensitivity comparisons beyond Ishigami, general q-batch
native constraints and multi-output/batch functional active learning.
External real process data, broader specialized model and GPU validation
are also outside the completed reference scope. No additional model family,
factory, mandatory dependency, or separate CI workflow is needed for this
validation phase.
