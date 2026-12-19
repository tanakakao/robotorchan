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
