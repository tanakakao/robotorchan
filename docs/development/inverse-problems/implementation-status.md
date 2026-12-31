# Implementation status

Phase 1 baseline and subsequent evidence are recorded below.
Baseline: 7d746d225b98e49787e0ea265db3b541a62973b1.

| Phase | Topic | Status | Evidence | PR and merge |
| --- | --- | --- | --- | --- |
| 1 | Audit and prototype | Merged | [Reuse matrix](architecture.md#reuse-matrix) and [numerical evidence](#deterministic-smoke-evidence) | [#2290](https://github.com/tanakakao/robotorchan/pull/2290) `80337399a` |
| 2 | Problem contracts | Merged | [Contract](architecture.md#continuous-inverse-problems) and [tests](#phase-2-evidence) | [#2291](https://github.com/tanakakao/robotorchan/pull/2291) `e3f937501` |
| 3 | Priors and likelihoods | Merged | [Target contract](architecture.md#priors-and-additive-observation-errors) and [tests](#phase-3-evidence) | [#2292](https://github.com/tanakakao/robotorchan/pull/2292) `d3e62957c` |
| 4 | Deterministic and MAP | Merged | [Estimators](architecture.md#multistart-estimation-in-physical-coordinates) and [tests](#phase-4-evidence) | [#2293](https://github.com/tanakakao/robotorchan/pull/2293) `ab84e208e` |
| 5 | Sampling | Merged | [Usage](architecture.md#sampling-in-inference-coordinates) and [diagnostics](#phase-5-evidence) | [#2294](https://github.com/tanakakao/robotorchan/pull/2294) `e62bd5336` |
| 6 | SMC and VI | Merged | [Usage](architecture.md#tempered-smc-and-diagonal-vi) and [experiments](#phase-6-evidence) | [#2295](https://github.com/tanakakao/robotorchan/pull/2295) `2dab7af39` |
| 7 | GP forward surrogate | Merged | [Adapter](architecture.md#botorch-forward-surrogates) and [comparison](#phase-7-evidence) | [#2296](https://github.com/tanakakao/robotorchan/pull/2296) `de0640eb8` |
| 8 | Uncertainty-aware inference | Merged | [Likelihood](architecture.md#integrated-likelihoods) and [comparison](#phase-8-evidence) | [#2297](https://github.com/tanakakao/robotorchan/pull/2297) `19abb26d1` |
| 9 | Active inverse inference | Merged | [Design](architecture.md#posterior-weighted-simulation-design) and [comparison](#phase-9-evidence) | [#2299](https://github.com/tanakakao/robotorchan/pull/2299) `651eb3774` |
| 10 | Likelihood-free inference | Merged | [Usage](architecture.md#likelihood-free-inference) and [validation](#phase-10-evidence) | [#2300](https://github.com/tanakakao/robotorchan/pull/2300) `b78657d49` |
| 11 | Neural SBI adapters | Merged | [Usage](architecture.md#neural-sbi-adapters) and [validation](#phase-11-evidence) | [#2301](https://github.com/tanakakao/robotorchan/pull/2301) `6674abcf1` |
| 12 | Functional inverse problems | Merged | [Usage](architecture.md#functional-inverse-problems) and [validation](#phase-12-evidence) | [#2302](https://github.com/tanakakao/robotorchan/pull/2302) `5bf59c4c7` |
| 13 | Physics-informed inversion | Merged | [Usage](architecture.md#physics-informed-inversion) and [validation](#phase-13-evidence) | [#2303](https://github.com/tanakakao/robotorchan/pull/2303) `7a3fb1cc5` |
| 14 | Dynamic inverse problems | Merged | [Usage](architecture.md#dynamic-inverse-problems) and [validation](#phase-14-evidence) | [#2304](https://github.com/tanakakao/robotorchan/pull/2304) `f513c1197` |
| 15 | Multi-fidelity inversion | Merged | [Usage](architecture.md#multi-fidelity-inversion) and [validation](#phase-15-evidence) | [#2305](https://github.com/tanakakao/robotorchan/pull/2305) `4b5206a33` |
| 16 | High-dimensional identifiability | Merged | [Usage](architecture.md#high-dimensional-identifiability) and [validation](#phase-16-evidence) | [#2306](https://github.com/tanakakao/robotorchan/pull/2306) `0e0f211ee` |
| 17 | Sequential inference and design | Merged | [Usage](architecture.md#sequential-inference-and-design) and [validation](#phase-17-evidence) | [#2307](https://github.com/tanakakao/robotorchan/pull/2307) `40838b23c` |
| 18 | Discovery and workflow | Merged | [Usage](architecture.md#discovery-and-workflow) and [validation](#phase-18-evidence) | [#2308](https://github.com/tanakakao/robotorchan/pull/2308) `cc4ec0c61` |
| 19 | Visualization and benchmarks | Merged | [Usage](architecture.md#posterior-visualization-and-benchmarks) and [validation](#phase-19-evidence) | [#2309](https://github.com/tanakakao/robotorchan/pull/2309) `d8e25e7dd` |
| 20 | Documentation and final audit | Ready for review | [Guide](../../guide/38_inverse_problems.md) and [audit](#phase-20-evidence) | [#2310](https://github.com/tanakakao/robotorchan/pull/2310) |

For each phase record PR, commit, changed APIs, reuse decisions, test commands and
results, benchmark configuration and artifacts, CI status, limitations and next actions.
Statuses: Not started, In progress, Blocked, Ready for review, Merged, Verified.
Merged does not imply numerical verification. Keep failed checks visible.

## Phase 1 evidence

Prototype commit `00e5b0bbb`. No API, dependency, model registry or notebook
changes. Reuse GaussianCalibration, MAP, Laplace, identifiability and the
experimental design covariance update. See [upstream checks](research-survey.md)
and [protocol](benchmark-plan.md). Deterministic CPU smoke only, no research
artifacts. Maximum absolute errors across both ranks were 3.176e-7 for the
mean and 1.665e-16 for Laplace covariance.

Local checks in Bash with OMP_NUM_THREADS=1:

```bash
ruff check .
ruff format --check .
pytest -qs tests/physics/test_inverse_linear_gaussian.py
pytest -q tests/physics tests/acquisition/test_{parameter_design,particle_information}.py tests/functional/test_functional_uncertainty.py tests/temporal/test_state_space.py tests/uq/test_{propagation,posterior_sensitivity}.py tests/workflow/test_configuration_scientific.py
```

Both Ruff checks passed (2292 files formatted consistently). Two prototype
cases passed, included in 309 passing tests with 32 warnings in the wider run.
Warnings include existing GP scaling and sensitivity Cholesky jitter.
Full local regression, notebooks, research benchmarks and stochastic accuracy
comparisons were not run. Bibliographic cross-checks used upstream documentation and research
bibliographies. Direct publisher verification remains limited by network access. Next technical work is Phase 2 shape and failure contracts.

[PR #2290](https://github.com/tanakakao/robotorchan/pull/2290) includes
protocol commit `1220f2219`. At 6014e92d4 GitHub Actions reported 39 successes, one skip and four failures.
The documentation job and Python 3.11–3.13 tests rejected the standalone
phase file under the layout and inventory contracts. Moved its content to
architecture.md and this ledger without changing those checks.

After relocation, all commands in .github/workflows/documentation-links.yml
passed locally, as did the following 26 tests. Final PR checks passed (43 successes, one manual skip) after retrying UCI HTTP 504 failures.

```bash
OMP_NUM_THREADS=1 pytest -q tests/test_repository_layout.py tests/docs/test_documentation_inventory.py tests/physics/test_inverse_linear_gaussian.py
```

## Deterministic smoke evidence

Run `OMP_NUM_THREADS=1 pytest -qs tests/physics/test_inverse_linear_gaussian.py`.
CPU float64, Python 3.12.14, torch 2.15.0+cpu, BoTorch 0.18.1,
GPyTorch 1.15.2 and linear_operator 0.6.2. No RNG or jitter.
Start at prior mean, max_iter=100. For y = A theta + e, independent Gaussian
prior (m,P) and error covariance R = diag(0.2,0.3,0.4) + 0.1 **11**ᵀ,
solve (A P Aᵀ + R) Gᵀ = A P by Cholesky. Compare to m + G(y − A m)
and P − G A P. This observation-space calculation is independent of the
autograd Hessian and design precision update. Errors are maximum absolute entries.

| Rank | Forward calls | Gradient norm | MAP error | Laplace covariance error | Design covariance error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 8 | 1.076e-6 | 1.545e-7 | 1.110e-16 | 9.714e-17 |
| 1 | 7 | 4.276e-6 | 3.176e-7 | 1.665e-16 | 3.886e-16 |

Calls count mean evaluations during MAP and Laplace, excluding analytic
matrix operations and the independent rank diagnostic. Duplicating the first
column leaves only the sum observable. Posterior covariance off-diagonal changes
from +0.0299 to −0.2766. Proper posterior curvature alone would miss this issue.

External smoke in a disposable environment used OpenTURNS GaussianLinearCalibration
with model observations A m, gradient A, column y, m, P, R and QR, then run()
and getResult().getParameterPosterior(). Max mean/covariance errors were
4.44e-16/1.11e-16 and 3.33e-16/2.78e-16 respectively. One supplied batch
prediction and analytic Jacobian per case, zero internal simulator callbacks.
The initially tried LinearBayesianCalibration lookup failed. No speed ranking
is justified across these different access models.

## Phase 2 evidence

Base main `80337399a2c8d63457316e48863037fce83752e8` includes merged PR #2290.
Implementation `cecf6605f` adds inverse/problem.py and inverse/__init__.py,
tests/inverse/test_inverse_problem.py and a public namespace check. InverseProblem
and InverseEvaluation reuse continuous bounds validation and compose with
the existing physics likelihood and solver results. No dependency changes.

```bash
ruff check .
ruff format --check .
OMP_NUM_THREADS=1 pytest -q tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/test_repository_layout.py tests/physics/test_*calibration*.py tests/physics/test_inverse_linear_gaussian.py
```

Local Python 3.12.14, torch 2.15.0+cpu, BoTorch 0.18.1. Both Ruff checks
passed. 110 tests passed with one existing BoTorch standardization warning.
The deterministic masked Gaussian test uses no seed, unit prior variance,
zero prior mean, sensitivities [1, 2] and retained noise correlation 0.5
with unit variances. From zero initialization the float64 MAP absolute error
against 1.2 was zero, gradient norm 4.44e-16 and Laplace variance absolute
error against 0.2 was 2.78e-17. This is a smoke test with no benchmark artifacts.

Device mismatch tests use meta tensors. CUDA, full local regression,
notebooks and research benchmarks were not run locally. Phase 3 should
address prior support, normalized observation densities and correlated noise.

[PR #2291](https://github.com/tanakakao/robotorchan/pull/2291) includes
documentation commit `38ca5c34a`. The architecture example and all commands
in documentation-links.yml passed locally. Final Phase 2 CI passed at 2bb7df8fd (43 successes, one manual skip).

The first Python 3.11 CI run flagged formatting in the newly added Markdown
example. Applied Ruff to architecture.md and repeated both repository-wide
Ruff checks including documentation.

Full collection then revealed an import collision with tests/workflow/test_problem.py.
Renamed the inverse test module to test_inverse_problem.py and checked collection
alongside the workflow tests. Production code is unchanged.

## Phase 3 evidence

Based on main `e3f9375016ae2837ccb205ee03220202963962c6` after PR #2291 merged.
Commit `8da51fd52` adds inverse/posterior.py, exports InversePosterior from
inverse/__init__.py and adds tests/inverse/test_inverse_posterior.py.
See architecture.md for the physical and raw coordinate conventions.
Reuses the calibration likelihood, torch distributions and transforms.
No new solver, registry entry, dependency or notebook.

```bash
ruff check .
ruff format --check .
OMP_NUM_THREADS=1 pytest -q tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/physics/test_*calibration*.py tests/physics/test_inverse_linear_gaussian.py
```

Deterministic CPU float64 smoke, Python 3.12.14, torch 2.15.0+cpu,
BoTorch 0.18.1. No seed, jitter or research artifacts. With unit slope,
trapezoidal integration over [-100, 100] at 20001 nodes gave masses
1.0000000000000002 (standard normal) and 0.9999999981039985 (Student t,
5 degrees of freedom, unit scale). The finite interval excludes some tail mass.
Masked Gaussian log likelihoods agreed with a marginal times a conditional
to maximum absolute error 3.55e-15. MAP from zero was 1.2 with gradient
norm 4.44e-16 and Laplace variance 0.19999999999999998. Elementwise and
vector exponential transforms recovered the standard normal raw prior
from a lognormal physical prior, including the target gradient.

Limitations include fixed additive noise and equal-dimensional bijections.
CUDA, full regression, notebooks and research benchmarks were not run locally.
Phase 4 should compare constrained and multistart MAP in declared coordinates.

[PR #2292](https://github.com/tanakakao/robotorchan/pull/2292) includes
documentation commit `7a0f7d9de`. Local results were 105 tests passed with
one existing BoTorch standardization warning. Ruff lint and format, the
architecture example and documentation-links.yml commands passed.
Phase 3 final CI passed at 98a23d5cb (43 successes, one manual skip).

## Phase 4 evidence

Based on main `d3e62957c37ef05c732cd4711b5a6d41678c6863` after #2292 merged.
Commit `73c104103` adds inverse/optimization.py, public exports in
inverse/__init__.py and tests/inverse/test_inverse_optimization.py.
InverseFit, fit_inverse_least_squares and fit_inverse_map reuse the existing
calibration solver for free parameters and BoTorch scipy_minimize for boxes.
See architecture.md for usage and diagnostics. No new dependencies.

```bash
ruff check .
ruff format --check .
OMP_NUM_THREADS=1 pytest -q tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/physics/test_*calibration*.py tests/physics/test_inverse_linear_gaussian.py
```

Deterministic CPU float64 smoke, Python 3.12.14, torch 2.15.0+cpu,
BoTorch 0.18.1, SciPy 1.18.1. No seed or jitter. Use the architecture
example with y=4, standard normal prior and error, starts (0, -1.5, 1.5)
and max_iter=100. For linear cases replace square with the identity.
Counts include final diagnostics and exclude separate Laplace evaluation.

| Forward and box | Least squares estimates | MAP estimates | LS calls | MAP calls |
| --- | --- | --- | --- | --- |
| Identity, free | 4, 4, 4 | 2, 2, 2 | 4, 4, 4 | 4, 4, 4 |
| Identity, [-3, 3] | 3, 3, 3 | 2, 2, 2 | 3, 3, 3 | 4, 4, 5 |
| Square, [-3, 3] | 0, -2.00000027, 2.00000027 | 0, -1.87082874, 1.87082874 | 2, 8, 8 | 2, 8, 8 |

The nonzero solutions match ±2 and ±sqrt(3.5) within 3e-7. Starting
at zero stalled for both methods despite zero gradient. Laplace rejected
negative curvature there. At the selected nonzero MAP the local variance
was 0.0714285663 versus 1/14. Linear MAP variance was 0.5 to rounding.
A separate masked two-parameter example hits opposing bounds with a nonzero
raw gradient and zero projected gradient. The tests also retain an iteration
limit report. These smoke checks provide no global optimality guarantee.

No CUDA, full local regression, notebooks or research benchmarks were run
locally. Phase 5 should evaluate chain mixing across the two signs.

[PR #2293](https://github.com/tanakakao/robotorchan/pull/2293) includes
documentation commit `0abf13b7b`. Local results were 119 passing tests and
one existing BoTorch standardization warning. Ruff lint and format, the
architecture example and all documentation-links.yml commands passed.
Phase 4 final CI passed at dcdcdc58f (43 successes, one manual skip).

## Phase 5 evidence

Base main `ab84e208e3ab7905c559801e8961b5fdbc4dc205` includes merged PR #2293.
Commit `58c4d7202` adds inverse/sampling.py, exports sample_inverse_pyro,
PyroSamplingResult, inverse_chain_diagnostics and ChainDiagnostics, and adds
tests/inverse/test_inverse_sampling.py. The inverse-sampling extra in
pyproject.toml is exercised by the existing fully-bayesian-extra CI job.
See architecture.md for use and research-survey.md for dependency choices.

```bash
ruff check .
ruff format --check .
OMP_NUM_THREADS=1 pytest -q tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/physics/test_*calibration*.py tests/physics/test_inverse_linear_gaussian.py
```

Local Python 3.12.14, torch 2.15.0+cpu, BoTorch 0.18.1, Pyro 1.9.3,
ArviZ Stats 1.4.0. After a Ruff SIM300 fix and the HMC comparison below,
both Ruff checks passed and 134 tests passed with one existing BoTorch
standardization warning. Seed replay, caller torch RNG restoration on success
and failure, folded scale detection and constant chains are covered.

### Transformed Gaussian smoke comparison

Use the architecture example, float64, seed 1000, starts (-1, 0, 1, 2),
150 warmup and 500 retained per chain. The raw posterior has mean and
variance 0.5. Run sample_calibration_mcmc with scale 1 and a local generator,
then sample_inverse_pyro with target acceptance 0.8. ESS and rank R-hat
are computed on raw draws. Counts include adaptation. Times in seconds
are single local observations including sampler setup, excluding ArviZ.
The runs share draw counts, not cost. No superiority claim is intended.

| Method | Mean | Variance | Acceptance range | Divergences | R-hat | Bulk ESS | Tail ESS | Target calls | Seconds |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Random walk | 0.5311 | 0.4965 | 0.568–0.612 | N/A | 1.0058 | 381 | 425 | 2604 | 1.26 |
| NUTS | 0.4907 | 0.5046 | 0.934–0.968 | 0 | 1.0049 | 703 | 1055 | 6823 | 33.14 |
| HMC default 2π | 0.4121 | 0.4480 | 0.932–0.984 | 0 | 1.0337 | 126 | 408 | 17496 | 90.08 |
| HMC π/2 | 0.5122 | 0.4958 | 0.878–0.932 | 0 | 1.0018 | 824 | 1162 | 3332 | 15.65 |

The random walk missed the initial bulk ESS target of 400. Default HMC
missed that and the R-hat target of 1.01. In the first short HMC test
(two chains, 100 warmup, 250 draws), bulk ESS 38.47 failed the preselected
smoke floor of 40. Added a trajectory length option and checked the Gaussian
quarter-period with the same seed and unchanged floor. This follow-up is
exploratory. It does not select a universal default or use final research seeds.

For the bimodal target proportional to exp(-0.5 ((θ² − 4)/0.1)²), two
random walks from ±2 (seed 1000, scale 0.05, 50 warmup, 400 retained)
never switched sign. ArviZ Stats 0.8.0 reported R-hat 1.8477, bulk ESS
2.99 and tail ESS 174 despite acceptance rates 0.4925 and 0.55.

CPU serial chains only. No research artifacts, SBC, CUDA runs, full local
regression or local notebook suite. Phase 6 should compare existing diagonal
VI against reference moments before deciding on tempered SMC.

[PR #2294](https://github.com/tanakakao/robotorchan/pull/2294) includes
documentation commit `9f4458083`. All documentation-links.yml commands
passed locally. Phase 5 final CI passed at 99eaffa19 (43 successes, one manual skip).

## Phase 6 evidence

Base main `e62bd5336c0d5c8ebbff07565d0e0e03b486d89a` includes merged PR #2294.
Commit `b08dbd1c9` adds inverse/smc.py, exports TemperedSMCResult and
sample_inverse_smc from inverse/__init__.py, and adds tests/inverse/test_inverse_smc.py.
The architecture guide records why the static likelihood path needs a separate
sampler and why fit_calibration_variational can be reused unchanged.
No dependency, registry, CI or notebook changes.

```bash
ruff check .
ruff format --check .
OMP_NUM_THREADS=1 pytest -q tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/physics/test_*calibration*.py tests/physics/test_inverse_linear_gaussian.py
```

### Numerical checks

CPU float64, Python 3.12.14, torch 2.15.0+cpu, BoTorch 0.18.1.
SMC uses 4096 particles, ESS fraction 0.8, two moves per resampling
and a 100-stage cap. Seeds 1000–1019. Report means and Monte Carlo
standard errors across independent runs. The automated moment tests use
12 seeds and 2048 particles with six-standard-error smoke tolerances.

For the architecture example, y=1 measures the sum of two independent
standard normal coordinates with noise SD 0.5. Posterior precision is
I + 4 11ᵀ. The exact mean is (4/9, 4/9), marginal variances are 5/9 and
covariance is −4/9. The optimal diagonal reverse-KL variance is 1/5.
VI runs Adam for 250 steps with 16 draws per step, learning rate 0.03,
zero initial location and unit initial scales. At seed 1000 the average
reported objective rose from −6.115 in the first 25 steps to −4.884 in
the last 25. Estimated variances were 0.206 and 0.192.

| Linear quantity | SMC mean | Standard error |
| --- | ---: | ---: |
| First location | 0.44417 | 0.00353 |
| Second location | 0.44438 | 0.00329 |
| First variance | 0.55816 | 0.00380 |
| Second variance | 0.55842 | 0.00438 |
| Covariance | −0.44673 | 0.00398 |

At seed 1000, temperatures were 0.12096, 0.41511 and 1 with pre-resampling
ESS 3276.8, 3276.8 and 3430.9. Move acceptance rates were 0.715 and 0.491.
Each linear run used 20480 forward inputs.

For y=4, forward θ², Gaussian prior SD 2 centered at zero and noise SD 0.2,
SMC used eight stages and 61440 inputs per run. The estimated probability
of θ > 0 was 0.49808 (SE 0.00400, range 0.46004–0.53638), versus 0.5.
The second moment was 3.98979 (SE 0.00156). Normalized grid quadrature
gave 3.98997473 on both [-6, 6] with 12001 nodes and [-12, 12] with
48001 nodes. At seed 1000, move acceptance fell from 0.727 to 0.047.
Both modes were represented here, but prior proposals can become inefficient
and resampling can lose modes.

Across the same 20 linear seeds, VI mean coordinates averaged 0.4341
and 0.4343 (SE 0.0079, 0.0081), variances 0.1994 and 0.1986 (SE 0.0032,
0.0032), and covariance exactly zero by construction. Paired absolute
errors (VI minus SMC) averaged 0.0162 and 0.0189 for locations (SE 0.0047,
0.0047) and 0.3430 and 0.3415 for variances (SE 0.0040, 0.0044).
VI used 4000 scalar evaluations per seed versus 20480 batched inputs for
SMC. This comparison illustrates the diagonal approximation at different
budgets. It does not establish a cost advantage. A preliminary standalone
comparison script omitted target initialization and was corrected before
collecting these results.

[PR #2295](https://github.com/tanakakao/robotorchan/pull/2295) includes
documentation commit `ac24667ec`. All 148 local tests selected above passed
with one existing BoTorch standardization warning. Ruff lint and format,
the architecture example and documentation-links.yml commands passed.
Phase 6 final CI passed at 3b484a88a (43 successes, one manual skip). No evidence estimate, SBC, CUDA tests,
research artifacts or full local regression or notebook runs. Next, Phase 7
should compare direct inference with a native BoTorch forward surrogate.

## Phase 7 evidence

Base main `2dab7af398b1c1107870aa2a5c9a4808559bb910` includes merged PR #2295.
Commit `13d3b3a4c` adds inverse/surrogate.py, exports BoTorchForward and
evaluate_surrogate, shares validation and selection in inverse/problem.py,
and adds tests/inverse/test_inverse_surrogate.py. See architecture.md for
usage. No changes to models, registries, dependencies, notebooks or CI.

```bash
ruff check .
ruff format --check .
OMP_NUM_THREADS=1 pytest -q tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/functional/test_functional_uncertainty.py tests/physics/test_*calibration*.py tests/physics/test_inverse_linear_gaussian.py
```

### Direct and plug-in inference

CPU float64, Python 3.12.14, torch 2.15.0+cpu, BoTorch 0.18.1,
GPyTorch 1.15.2. Use the nonlinear example in architecture.md, y=0.6,
normal prior (mean 0.5, SD 0.35) restricted to [0,1], noise SD 0.08
and starts 0.2, 0.5, 0.8. For quadrature sum target.log_likelihood(grid)
and target.prior.log_prob(grid) on 4097 equally spaced points, subtract
log(2) at the endpoints and normalize by softmax. Direct mean and variance
changed by less than 4e-12 from 2049 points on this bounded support.
The reference uses 4097 direct predictions, independently of training.

| Forward model | Mean | Variance | MAP from first start |
| --- | ---: | ---: | ---: |
| Direct callable | 0.619071715 | 0.013732123 | 0.676798572 |
| GP mean, 25 equally spaced points | 0.619048851 | 0.013732721 | 0.676951561 |
| Same data, fitted GP mean | 0.619110431 | 0.013728680 | 0.676766462 |

For the third row set torch.manual_seed(1000) and call BoTorch
fit_gpytorch_mll on ExactMarginalLogLikelihood(model.likelihood, model)
before inference. Fitted lengthscale 0.424005. The MAP moved closer to
the direct estimate while the errors in both posterior moments increased.
No universal improvement from marginal likelihood optimization is inferred.

### Paired training designs

Use the first N points of torch.quasirandom.SobolEngine(1, scramble=True,
seed=seed) in double precision per seed 1000–1019. Condition SingleTaskGP on
N simulator calls with variance 1e-6 and the initial hyperparameters.
Report mean absolute differences from the direct moments and their standard
errors over 20 paired designs. Each plug-in grid uses 4097 surrogate means
without further simulator calls.

| N | Mean error | SE | Variance error | SE |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 2.9572e-4 | 5.9779e-5 | 4.6598e-5 | 1.4364e-5 |
| 25 | 1.6108e-5 | 2.5338e-6 | 4.5508e-6 | 5.3275e-7 |
| 50 | 1.4030e-5 | 1.4857e-6 | 1.2004e-6 | 1.5342e-7 |
| 100 | 1.3318e-5 | 4.3287e-7 | 4.2671e-7 | 6.9991e-8 |

Paired error decreases from 10 to 100 were 2.8240e-4 (SE 5.9902e-5)
for mean and 4.6172e-5 (SE 1.4329e-5) for variance. This is a numerical
comparison on one smooth simulator. It does not measure calibration,
equal-cost superiority or the benefit of integrated GP uncertainty.

Tests check task-major and interleaved covariance, masking across both axes,
native single and multiple outputs, gradients, shape errors, memory limits
and unsupported joint moments. Phase 8 should add the latent covariance to
the observation law only under explicit independence assumptions.

[PR #2296](https://github.com/tanakakao/robotorchan/pull/2296) includes
documentation commit `d4eb29925`. The local selection passed 167 tests
with one existing BoTorch standardization warning. Ruff lint and format,
the architecture example and documentation-links.yml commands passed.
Full local regression, notebooks, CUDA and research-scale SBC were not run.
Phase 7 final CI passed at 019dd143b (43 successes, one manual skip).

## Phase 8 evidence

Base main `de0640eb8bd06af06e4895e1d1ce34722a25efcb` includes merged PR #2296.
Commit `dc641dff4` extends InversePosterior in inverse/posterior.py with
marginalize_surrogate, discrepancy_covariance, max_covariance_bytes and
quadrature_order. Tests extend tests/inverse/test_inverse_surrogate.py.
See architecture.md for the opt-in contract. No new models, dependencies,
registry entries, notebooks or workflows.

Reuse evaluate_surrogate for one latent query and the functional and
reduction covariance layout, gaussian_calibration_log_likelihood for the
scalar Gaussian case, torch distributions for batches and uq.quadrature_rule
for deterministic non-Gaussian integration. GaussianCalibration still owns
conditional discrepancy prediction. No changes to temporal likelihoods,
experimental design or sensitivity estimators.

```bash
ruff check .
ruff format --check .
OMP_NUM_THREADS=1 pytest -q tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/functional/test_functional_uncertainty.py tests/physics/test_*calibration*.py tests/physics/test_inverse_linear_gaussian.py tests/uq/test_advanced_propagation.py
```

### Paired posterior moment errors

Repeat the Phase 7 nonlinear CPU float64 comparison with the same package
versions, scrambled Sobol seeds 1000–1019, budgets, fixed hyperparameters,
training variance 1e-6 and measurement SD 0.08. Set D to zero. For each
design evaluate both targets on the same 4097-point grid with no extra
simulator calls. Compare with the direct reference above. Entries are
mean absolute errors and paired changes (integrated minus plug-in) with
standard errors across 20 designs. Doubling from 2049 to 4097 points
changed integrated moments by at most 1.14e-11 on the fixed support.

| Calls | Mean plug-in | Mean integrated | Change (SE) | Variance plug-in | Variance integrated | Change (SE) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 2.9572e-4 | 2.9232e-4 | -3.39e-6 (3.76e-6) | 4.6598e-5 | 4.5344e-5 | -1.25e-6 (1.15e-6) |
| 25 | 1.6108e-5 | 1.6665e-5 | 5.57e-7 (4.57e-7) | 4.5508e-6 | 5.0439e-6 | 4.93e-7 (5.77e-8) |
| 50 | 1.4030e-5 | 1.4945e-5 | 9.14e-7 (1.02e-7) | 1.2004e-6 | 1.3574e-6 | 1.57e-7 (4.92e-8) |
| 100 | 1.3318e-5 | 1.3837e-5 | 5.19e-7 (2.75e-9) | 4.2671e-7 | 3.9141e-7 | -3.53e-8 (2.91e-8) |

Mean error increased at 25, 50 and 100 calls. Integrating the conditional
GP uncertainty gives no uniform accuracy gain on this smooth example.
These numerical checks do not establish calibration or cost superiority.

For additive Student-t errors (4 degrees of freedom, scale 0.3), discrepancy
SD 0.2 and residuals 0.5 and 0.1, compare against scipy.integrate.quad over
standard normal coordinates from -12 to 12. Maximum absolute log density
errors were 4.60e-5, 2.43e-7, 7.33e-12 and 1.73e-16 at orders 8, 16, 32
and 64. The rule requires low dimension and a nonsingular added covariance.
Tests also compare masked correlated Gaussian densities in both output
layouts, check gradients through latent uncertainty and exercise MAP.

Full local regression, CUDA, notebooks, SBC and research artifacts were
not run. Phase 9 will address posterior-targeted simulation selection.

[PR #2297](https://github.com/tanakakao/robotorchan/pull/2297) includes
documentation commit `daf97da14`. The local selection above passed 178
tests with two existing BoTorch scaling warnings. Rerunning
`pytest -q tests/inverse/test_inverse_surrogate.py` with an additional
Student-t plus latent GP trapezoidal reference and gradient check passed
all 17 tests (179 distinct tests across both runs). Ruff lint and format,
the architecture example and documentation-links.yml checks passed.
Phase 8 final CI passed at ad473448b (43 successes, one manual skip).

## Phase 9 evidence

Base main `19abb26d1b5d71a813f07d1b21f16257d97d20c9` includes merged PR #2297.
Commit `f8f53fd9c` adds inverse/active.py, exports
`inverse.make_inverse_variance_reduction`, tests it in
tests/inverse/test_inverse_active.py and adds the paired experiment
in benchmarks/active_learning/inverse_design.py. See
[the protocol](benchmark-plan.md#phase-9-numerical-comparison) and
[the acquisition assumptions](architecture.md#posterior-weighted-simulation-design).
The factory derives physical posterior masses using InversePosterior and
returns the existing scalar qFunctionalVariance. No acquisition class,
capability, registry, dependency, notebook or CI changes.

```bash
ruff check .
ruff format --check .
OMP_NUM_THREADS=1 pytest -q tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/functional/test_functional_al.py tests/physics/test_physics_active_learning.py tests/acquisition/test_{parameter_design,particle_information,simulation_design}.py tests/temporal/test_temporal_active.py tests/uq/test_advanced_propagation.py
OMP_NUM_THREADS=1 python benchmarks/active_learning/inverse_design.py --budget 100 --seeds $(seq 1000 1019) > inverse-design.jsonl
```

### Fixed-data comparison

CPU float64, Intel Xeon Platinum 8573C, Python 3.12.14, torch 2.15.0+cpu,
BoTorch 0.18.1 and GPyTorch 1.15.2. On [0, 1] use
g(x) = (2x − 1)² + 0.1 sin(4πx), Normal prior (mean 0.55, SD 0.35)
restricted to this interval, observation 0.36, Gaussian error SD 0.08.
Trapezoidal quadrature at 4097 points gives mean 0.626902291,
variance 0.069799925 and mass below 0.5 of 0.286847626. The shared
direct reference uses 4097 simulator values outside the training budget.
Each script run recomputes this reference for each method and seed.
The acquisition never sees the reference solution.

Use 256 scrambled Sobol points per seed, ten shared initial calls and
q=1 without replacement. Random uses a uniform index with a local generator
seeded by the design seed. Sobol takes the next point in order. Variance
uses qPosteriorVariance. Local multiplies that score by posterior mass.
Weighted IVR uses 128 equal-volume midpoints and measurement_scores.
The log density comparison uses the same nodes and models log likelihood
directly. Each new log likelihood uses one simulator call. Rebuild
SingleTaskGP with default hyperparameters and updated standardization
at each step. Use a fixed training variance 1e-6 in the modeled units
as a numerical nugget for this deterministic simulator. On development
seed 0 the default GPyTorch floor increased the log GP noise after
standardization. Set min_fixed_noise(double_value=1e-10) during model
construction to preserve the declared variance before evaluation.
The forward methods use the Phase 8 integrated likelihood and the log
GP uses the lognormal expectation. The comparison changes both the
surrogate and acquisition for the last method.

All 20 paired seeds completed for each method (480 checkpoint records).
Doubling the grid resolution from 2049 to 4097 passed rtol 1e-6 and
atol 1e-8 for all three statistics at every checkpoint. Each cell gives
mean absolute errors in mean, variance and left mass, in that order.

| Policy | 10 calls | 25 calls | 50 calls | 100 calls |
| --- | --- | --- | --- | --- |
| random | 0.00172, 0.000338, 0.00247 | 0.000405, 6.83e-05, 0.000603 | 8.57e-05, 2.61e-05, 0.000161 | 7.69e-05, 1.46e-05, 0.00011 |
| sobol | 0.00172, 0.000338, 0.00247 | 0.000125, 3.42e-05, 0.000236 | 6.79e-05, 1.41e-05, 9.53e-05 | 0.000116, 1.67e-05, 0.00015 |
| variance | 0.00172, 0.000338, 0.00247 | 0.000186, 3.07e-05, 0.00023 | 0.000182, 3.16e-05, 0.000253 | 0.000164, 2.83e-05, 0.000238 |
| local | 0.00172, 0.000338, 0.00247 | 0.00037, 0.000114, 0.000647 | 0.000241, 7.63e-05, 0.000404 | 0.00014, 2.71e-05, 0.000213 |
| weighted_ivr | 0.00172, 0.000338, 0.00247 | 0.000337, 7.56e-05, 0.00058 | 0.000194, 5.79e-05, 0.000382 | 9.98e-05, 4.06e-05, 0.000221 |
| log_density_ivr | 0.051, 0.00784, 0.0811 | 2.49e-05, 8.93e-06, 4.39e-05 | 1.76e-05, 2.54e-06, 1.54e-05 | 0.000119, 1.72e-05, 0.00018 |

At 100 calls subtract each row's errors from weighted IVR errors.
Use robotorchan.benchmarks.compare_paired_bootstrap on seed-keyed error
vectors with 10000 resamples and seed 4000. Entries are mean differences
with pointwise 95% percentile intervals. Negative favors weighted IVR.

| Comparator | Mean | Variance | Left mass |
| --- | --- | --- | --- |
| random | 2.29e-05 [-3.47e-06, 4.73e-05] | 2.59e-05 [2.03e-05, 3.14e-05] | 0.000111 [6.77e-05, 0.00015] |
| sobol | -1.6e-05 [-3.55e-05, 2.38e-06] | 2.38e-05 [1.93e-05, 2.81e-05] | 7.06e-05 [3.55e-05, 0.000104] |
| variance | -6.46e-05 [-8.16e-05, -4.8e-05] | 1.22e-05 [8.17e-06, 1.61e-05] | -1.68e-05 [-4.85e-05, 1.34e-05] |
| local | -3.99e-05 [-8.97e-05, 8.2e-06] | 1.35e-05 [4.39e-06, 2.23e-05] | 8.13e-06 [-6.63e-05, 8.04e-05] |
| log_density_ivr | -1.92e-05 [-3.3e-05, -5.47e-06] | 2.33e-05 [2.02e-05, 2.64e-05] | 4.07e-05 [1.54e-05, 6.55e-05] |

Weighted IVR reduced mean error relative to variance sampling at 100
calls but increased variance error against every comparator. Random
and Sobol yielded smaller left-mass errors. The log GP performed poorly
at initialization and its errors rose again from 50 to 100. No method
consistently dominated. This fixed example cannot establish coverage.

Mean cumulative wall seconds at 100 calls follow. Simulation includes
conversion to log likelihood for the log GP. Fit includes cache creation,
acquisition includes pool updates, inference includes grid checks.
Reference construction is excluded. Peak process RSS was 588628 KiB.
Other tests ran concurrently for part of the run. Treat timing as
indicative only.

| Policy | Simulation | Fit | Acquisition | Inference |
| --- | ---: | ---: | ---: | ---: |
| random | 0.0273 | 1.88 | 0.0264 | 0.219 |
| sobol | 0.0331 | 2.05 | 0.0177 | 0.226 |
| variance | 0.0287 | 1.96 | 0.83 | 0.216 |
| local | 0.0191 | 2.02 | 1.98 | 0.239 |
| weighted_ivr | 0.0278 | 2.05 | 2.62 | 0.241 |
| log_density_ivr | 0.14 | 2.01 | 1.44 | 0.197 |

The 206 selected tests passed with seven existing BoTorch scaling
warnings in physics and UQ. Tests check physical posterior weights,
joint reduction against a dense solve, gradients, pending points,
optimize_acqf and actual conditioning, and the log GP score against
Gauss-Hermite integration of conditional density means. Ruff checks,
the combined Phase 7–9 example and documentation-links.yml checks passed.
No full local suite, notebooks, CUDA, SBC or persisted research report.
Phase 10 will address likelihood-free inference.

[PR #2299](https://github.com/tanakakao/robotorchan/pull/2299) includes
documentation commit `afd154ffd`. Phase 9 final CI passed at 64f275bf4 (43 successes, one manual skip).

## Phase 10 evidence

Base main `651eb37741d9e711b61173e39351a51d9c229af7` includes merged PR #2299.
Commit `12cbb5102` adds inverse/likelihood_free.py and public exports
sample_rejection_abc, RejectionABCResult, gaussian_synthetic_log_likelihood
and SyntheticLikelihoodResult. The optional extension here is synthetic
likelihood. Sequential ABC is deferred. InverseProblem evaluates simulated
observations, including the observation operator and mask. posterior.py
and smc.py share the physical prior sampler and bounds check with ABC.
Gaussian calibration supplies the normalized log density. No model,
acquisition, registry, dependency, notebook or workflow changes.

See [usage](architecture.md#likelihood-free-inference),
[protocol](benchmark-plan.md#phase-10-numerical-comparison) and
[executable comparison](../../../benchmarks/uq/inverse_likelihood_free.py).

```bash
ruff check .
ruff format --check .
OMP_NUM_THREADS=1 pytest -q tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/physics/test_{foundation,external_solver_fidelity,physics_calibration,inverse_linear_gaussian}.py tests/acquisition/test_simulation_design.py tests/uq/test_propagation.py
OMP_NUM_THREADS=1 python benchmarks/uq/inverse_likelihood_free.py > likelihood-free.jsonl
```

### ABC tolerance and summary loss

CPU float64, one thread, Intel Xeon Platinum 8573C, Python 3.12.14,
torch 2.15.0+cpu, BoTorch 0.18.1. The direct posterior for the two
readings has mean 2/3 and variance 1/3. For the mean Z of k readings
the prior predictive variance is 1 + 1/k. Conditional on Z, theta has
mean kZ/(k+1) and variance 1/(k+1). Integrate those moments over the
truncated normal for Z within tolerance of the observed statistic.
Use k=2 for the mean and k=1 for the first reading.

All settings completed 20 paired seeds with 131072 independent
simulations each. Estimates show averages and Monte Carlo standard
errors over seeds. The reference conditions on the acceptance event.
Times are total seconds per setting including simulation and inference.

| Summary | Tolerance | Mean accepted | Reference mean, variance | ABC mean (SE) | ABC variance (SE) | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean | 0.05 | 3069.15 | 0.66630, 0.33370 | 0.66449 (0.00226) | 0.33519 (0.00156) | 1.06 |
| Mean | 0.25 | 15255.30 | 0.65748, 0.34249 | 0.65732 (0.00129) | 0.34282 (0.00079) | 1.04 |
| Mean | 1.00 | 58752.60 | 0.53452, 0.45918 | 0.53501 (0.00079) | 0.45943 (0.00053) | 1.02 |
| First | 0.05 | 3709.85 | 0, 0.50021 | -0.00215 (0.00252) | 0.49535 (0.00217) | 0.77 |

Increasing tolerance from 0.05 to 1 increased acceptance but shifted
the mean by -0.12948 (paired 95% interval [-0.13302, -0.12572]).
Using only the first reading at 0.05 shifted it by -0.66664
([-0.67287, -0.66032]). Even at zero limiting tolerance this summary
loses the second reading. The script uses compare_paired_bootstrap
with 10000 resamples and seed 4000.

### Synthetic density and calibration checks

At theta = 0.5 the known joint log likelihood is -3.087877. The simulated
two-dimensional summary is exactly Gaussian here. Finite replicates alone
cause error in its estimated mean and covariance and bias the score.

| Replicates | Mean signed error | Mean absolute error (SE) | Seconds for 20 seeds |
| ---: | ---: | ---: | ---: |
| 10 | -1.116 | 1.232 (0.522) | 1.435 |
| 25 | -0.204 | 0.313 (0.080) | 0.025 |
| 50 | -0.197 | 0.239 (0.057) | 0.033 |
| 100 | -0.115 | 0.201 (0.030) | 0.030 |

Timing includes first-call overhead. Peak process RSS was 502088 KiB.
Calibration used the tolerance-smoothed data law in the protocol and
ranked truth against 99 accepted draws. At the fixed budget, seed 3019
gave only 30 draws. The 199 complete cases gave ten rank bins
[16, 16, 18, 23, 27, 16, 30, 13, 20, 20] and central rank coverage
184/199 (Wilson 95% interval 0.879–0.954).

A supplemental check retained those 30 draws and added three independent
batches for seed 3019 (seeds 23019, 33019, 43019), reaching 112 accepted.
Using the first 99 gave full-sample bins
[16, 16, 18, 23, 27, 17, 30, 13, 20, 20] and coverage 185/200 for ranks
5 through 94 (0.925, Wilson 95% interval 0.880–0.954). Calibration took
10.46 seconds including supplemental draws. This tests the smoothed model
only. Neither summary sufficiency in other models nor accuracy of Gaussian
synthetic likelihood follows from this rank check.

All 209 selected tests passed with two existing BoTorch standardization
warnings. tests/inverse/test_inverse_likelihood_free.py covers analytical
event moments, masks, bounds, summary and metric validation, empty results,
random stream restoration and singular covariance. Ruff checks and the
architecture example passed. No full local suite, notebooks, CUDA or
distribution-distance benchmark. Phase 11 will consider optional neural
SBI adapters.

[PR #2300](https://github.com/tanakakao/robotorchan/pull/2300) includes
documentation commit `8b086757a`. The documentation-links.yml checks
passed locally. Phase 10 final CI passed at a626d085c (44 successes, one manual skip).

Review identified that the relative rank cutoff could reject valid float32
covariances when summary units differ. The final check uses Cholesky
factorization. A regression test rescales one coordinate by 1e-4 and
verifies both covariance and the log density shift. Rerunning the full
comparison reproduced all estimates and calibration ranks.

## Phase 11 evidence

Base main `b78657d4959ec4caa7c194eaa48be5c9c8de9a63` includes merged PR #2300.
Commit `057e869c9` adds inverse/neural.py, exports fit_inverse_sbi and
SBIResult, introduces the inverse-sbi extra and exercises it in the existing
fully-bayesian-extra job. Core dependencies stay unchanged. The new
[adapter](architecture.md#neural-sbi-adapters) uses the inverse physical
prior sampler, InverseProblem.evaluate and the ABC summary checks.
GaussianCalibration and InversePosterior assume explicit observation
densities. GP active learning selects where to run simulators, and
experimental design chooses future physical measurements. Here the
training distribution is the physical prior times the simulator law.
The adapter runs no acquisition and implements no neural training loop.

### Backend and contract checks

Tested the Apache-2.0 [sbi](https://sbi.readthedocs.io/) 0.28.1 package
on CPU. The removed SNPE, SNLE and SNRE trainer names now correspond
to NPE (NPE_C), NLE (NLE_A) and NRE (NRE_B). These build the backend's
DirectPosterior, MCMCPosterior and MCMCPosterior respectively. A
development run on seed 0 with 256 simulated pairs and two epochs
produced finite potentials for all three. The short runs reached the
epoch limit. A float64 default torch dtype caused an upstream network
matrix dtype mismatch even with float32 data. The adapter now reports
that configuration before simulation.

```bash
ruff check .
ruff format --check .
# Core environment without sbi
OMP_NUM_THREADS=1 pytest -q tests/inverse/test_inverse_neural.py tests/inverse/test_inverse_likelihood_free.py
# With inverse-sbi and inverse-sampling
OMP_NUM_THREADS=1 pytest -q tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/physics/test_{foundation,external_solver_fidelity,physics_calibration,inverse_linear_gaussian}.py tests/acquisition/test_simulation_design.py tests/uq/test_propagation.py
OMP_NUM_THREADS=1 python benchmarks/uq/inverse_sbi.py > inverse-sbi.jsonl
```

Core-only testing passed 21 tests, skipping five backend cases.
The integration tests exercise actual training, native potentials, direct
sampling, replay, preservation of prior validation and CPU RNG state,
masks, summaries, bounds, extrapolation and invalid simulator output.

### Numerical comparison

See the [protocol](benchmark-plan.md#phase-11-numerical-comparison)
and [executable script](../../../benchmarks/uq/inverse_sbi.py).
Python 3.12.14, torch 2.15.0+cpu, BoTorch 0.18.1 and GPyTorch 1.15.2,
one thread on Intel Xeon Platinum 8573C. Use the standard normal prior,
two independent unit-variance normal readings conditional on theta,
and data (0, 2). Exact posterior mean and variance are 2/3 and 1/3.
For each seed 1000–1019 each trainer gets the same 1024 prior-predictive
pairs in one round, using its default network and validation split.
Use float32 for training and native posterior potentials, float64 for
trapezoidal weights, normalization, moments and references. No MCMC
samples enter the comparison.

For each seed-1000 fit evaluate 200 independent prior-predictive
datasets. Draw 99 independent samples per dataset from the discrete
posterior on the fine grid. Report the ten equal bins of ranks 0–99,
central rank coverage (5 through 94) and Wilson 95% intervals.

| Method | Rank counts | Coverage | Interval |
| --- | --- | ---: | ---: |
| SNPE | 9, 14, 24, 20, 26, 22, 25, 22, 18, 20 | 189/200 | 0.904–0.969 |
| SNLE | 9, 14, 25, 19, 22, 21, 27, 23, 15, 25 | 188/200 | 0.898–0.965 |
| SNRE | 9, 14, 20, 22, 20, 22, 26, 25, 16, 26 | 184/200 | 0.874–0.950 |

All three seed-1000 fits reached the epoch limit. SNPE coverage exceeded
nominal 90% even at the lower endpoint of this interval. The first bin
was underpopulated in all three fits on the shared datasets. These ranks
are conditional on a single training set per method. They do not establish
calibration across fits or sampling reliability.

### Paired errors and limitations

All 60 fits returned finite grid scores. The fixed observation lay
inside the simulated marginal ranges for every fit. Doubling resolution
and extending the grid from [-8, 8] to [-16, 16] changed moments by
at most 1.33e-7, within rtol 1e-6 and atol 1e-8. This checks integration
accuracy on these grids only. Report mean absolute errors with standard
errors across 20 seeds. The stopping column counts fits satisfying the
backend validation stopping rule. Wall seconds are averages per fit
including simulations, and per pair of grids excluding calibration.

| Method | Mean error (SE) | Variance error (SE) | Stopping rule | Fit seconds | Grid seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| SNPE | 0.06182 (0.01465) | 0.05721 (0.00857) | 7/20 | 8.08 | 0.38 |
| SNLE | 0.06392 (0.00913) | 0.04609 (0.00660) | 0/20 | 9.75 | 0.37 |
| SNRE | 0.04278 (0.00709) | 0.03953 (0.00637) | 9/20 | 7.44 | 0.11 |

Using compare_paired_bootstrap with 10000 resamples and seed 4000,
SNLE minus SNPE mean error was 0.00211 (95% interval -0.02226 to
0.02281) and variance error was -0.01111 (-0.02743 to 0.00287).
SNRE minus SNPE mean error was -0.01903 (-0.04794 to 0.00762)
and variance error was -0.01768 (-0.03119 to -0.00402).
The intervals are pointwise. With 44 fits hitting the 50-epoch limit
without satisfying the stopping rule, these results describe the
fixed budget only. They do not establish a general ranking. Peak
process RSS was 598580 KiB. Concurrent tests affected some timings.

[PR #2301](https://github.com/tanakakao/robotorchan/pull/2301) includes
documentation commit `70f4d2161`. With the optional backend installed
216 tests passed and one core-only check skipped. Eight warnings cover
the scalar flow limitation, deliberately short training and existing
BoTorch scaling checks. Ruff lint and format, the architecture example
and documentation-links.yml checks passed locally. No full local suite,
notebooks, CUDA, multi-round training, predictive scoring or MMD.
Phase 11 merged with 44 successful checks and one skip at `f722fb409`.

## Phase 12 evidence

Baseline `6674abcf10b2e356125a02c4bfb92bdffbaee634`. Implementation,
tests and executable comparison in `1d7e164b7`. The
[functional adapter](architecture.md#functional-inverse-problems)
adds coordinate_grid to BoTorchForward, make_functional_inverse_posterior
and LinearObservation. FunctionalData supplies node order, masks and noise.
Reuse coordinate_posterior, curve_covariance, the existing integrated
likelihood and Gaussian calibration. No GP, optimizer, quadrature rule,
acquisition function, sampling backend or dependency added.

```bash
OMP_NUM_THREADS=1 pytest -q -rs tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/functional/test_functional_{data,output_gp,uncertainty,al}.py tests/physics/test_inverse_linear_gaussian.py tests/physics/test_*calibration*.py
OMP_NUM_THREADS=1 python benchmarks/functional/inverse.py
```

CPU float64 on Xeon Platinum 8573C, Python 3.12.14, torch 2.15.0+cpu,
BoTorch 0.18.1, GPyTorch 1.15.2 and SciPy 1.18.1. The
[script](../../../benchmarks/functional/inverse.py) emits JSON Lines
following the [protocol](benchmark-plan.md#phase-12-numerical-comparison).

### Correlated sensor errors

All 200 paired datasets completed (3000–3199). With common variance
0.25 and independent variance 0.04 the average reading has variance
0.26 conditional on the parameter. Under the standard normal prior the
exact posterior variance is 0.26 / 1.26. Three target calls per fit
(1200 total) recovered the quadratic density. No simulator training.
The two methods shared 99 standard normal draws per dataset for ranks.

| Noise model | Mean absolute posterior mean error | Posterior variance | 90% coverage (Wilson 95%) | Rank counts in ten bins |
| --- | ---: | ---: | --- | --- |
| Joint | 3.05e-16 | 0.206349 | 184/200 (0.874–0.950) | 14,25,21,22,15,20,19,19,24,21 |
| Pointwise | 0.128355 | 0.067599 | 124/200 (0.551–0.684) | 48,22,9,10,6,12,8,14,20,51 |

Joint minus pointwise paired differences with percentile 95% intervals
(10000 bootstrap resamples, seed 4000) were -0.12836 [-0.14239, -0.11458]
in absolute mean error and +0.300 [0.240, 0.365] in coverage. The
variance difference was constant at +0.13875. Ignoring this positive
common noise counted shared information repeatedly. Total time 10.05 s.

### Irregular coordinate GP

Ten curves with five nodes each, fixed initial hyperparameters, seed 0.
Five sensors retained from eight, with independent variance 0.0025.
The largest absolute joint log likelihood difference from dense scalar
GP rows and a selection matrix was 2.77e-11 or less. Doubling from 2048
to 4096 subintervals over the full prior support changed all moments by
less than 1e-14. Direct evaluation used one curve per quadrature node.

| Likelihood | Posterior mean | Posterior variance |
| --- | ---: | ---: |
| Direct simulator | 0.43000000 | 0.000272125 |
| Plug-in mean | 0.43283882 | 0.000281145 |
| Joint latent covariance | 0.42796775 | 0.000503893 |
| Diagonal latent covariance | 0.42960899 | 0.000567420 |

The diagonal approximation gave the closest mean here. The plug-in
variance was closest to direct inference. The dense comparison checks
the integrated GP likelihood and does not establish surrogate fidelity.
Absolute area errors for 17, 33 and 65 squared-coordinate nodes were
5.588e-4, 1.399e-4 and 3.499e-5. The coarsest two refinements show
approximately second-order convergence. Even the finest grid retains
discretization error. GP setup took 0.021 s, both comparisons including
direct and dense checks took 0.414 and 0.689 s respectively. Peak process
RSS was 564236 KiB. Timings include contention with local tests.

Local checks passed with 230 tests, one skip (sbi installed) and seven
existing warnings from scalar flows, short training and BoTorch scaling.
The five new tests include gradients, cross-design blocks, masked
out-of-range nodes, channel selection, singleton dimensions, covariance
limits, invalid noise and mixed area and sensor measurements. The usage
example and repository Ruff lint and format passed. No full local suite,
CUDA, notebook execution, multichannel joint GP, MMD or predictive score.
Phase 13 covers physics-informed inversion.

[PR #2302](https://github.com/tanakakao/robotorchan/pull/2302) includes
documentation commit `4836ab0fb`. The documentation-links.yml checks
passed locally. Remote checks at `a2ebe7110` finished with 43 successes and one skip.

## Phase 13 evidence

Baseline `5bf59c4c770bdfafa655c3fd4ffcff6b207ec3db`. Implementation,
regression tests and comparison in `e42620986`. The
[physical calibration factory](architecture.md#physics-informed-inversion)
returns the existing GaussianCalibration. It connects PhysicalParameter
transforms and registered priors to the physical mean and the discrepancy
kernel without mutating parameter state. SimulatorAdapter handles external
point evaluations. The Phase 8 discrepancy check now also validates each
self covariance here. No new GP, likelihood, optimizer, sampler or dependency.
The functional inverse path still handles fixed covariance and joint
emulator uncertainty. Time evolution, design and sensitivity analysis
retain their respective temporal, acquisition and UQ APIs.

```bash
OMP_NUM_THREADS=1 pytest -q -rs tests/inverse tests/physics tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/acquisition/test_{parameter_design,particle_information}.py tests/uq/test_posterior_sensitivity.py
OMP_NUM_THREADS=1 python benchmarks/surrogates/physics_inverse.py
```

### Stiffness and discrepancy

The [script](../../../benchmarks/surrogates/physics_inverse.py) emits
JSON Lines for the [fixed comparison](benchmark-plan.md#phase-13-numerical-comparison).
CPU float64 on Xeon Platinum 8573C, Python 3.12.14, torch 2.15.0+cpu,
BoTorch 0.18.1, GPyTorch 1.15.2 and SciPy 1.18.1. All six cases completed.
No jitter, random data, estimated hyperparameters or inference seeds.
The scalar simulator was called 7690 times per case (46140 total)
across 9228 target evaluations. Peak RSS was 499248 KiB. Concurrent
tests affected timings. Times include setup and numerical integration.

For y = k x the projected reading is 1.2 N/mm with noise variance
0.01 / (xᵀx) = 0.004. A random offset disappears in this projection
because x sums to zero. A random slope adds 0.25 to that variance.
Combine with prior precision 4 and truncate the Gaussian posterior to
(0, 2). Compare the resulting SciPy truncnorm moments with integration
in raw coordinates after transforming every node to physical stiffness.

| Discrepancy | Prior center | Mean (N/mm) | Variance (N/mm)² | Whitened singular value | Wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 0.5 | 1.188976 | 0.003937 | 15.8114 | 8.62 |
| None | 1.5 | 1.204724 | 0.003937 | 15.8114 | 5.44 |
| Random slope | 0.5 | 0.854768 | 0.118077 | 1.9842 | 5.21 |
| Random slope | 1.5 | 1.323719 | 0.107205 | 1.9842 | 6.36 |
| Random offset | 0.5 | 1.188976 | 0.003937 | 15.8114 | 16.74 |
| Random offset | 1.5 | 1.204724 | 0.003937 | 15.8114 | 23.29 |

Maximum fine-grid absolute errors were 4.09e-12 in mean and 2.17e-12
in variance. Refining and expanding the grid changed either moment
by at most 6.02e-10. The two discrepancy covariances have identical
trace 0.625 N². Moving the prior center by 1 N/mm shifted the posterior
mean by 0.468951 N/mm with the random slope and 0.015748 N/mm in both
other cases. The known physical mean Jacobian has rank one throughout.
Its whitened singular value captures information loss here even though
the rank does not change. These results describe the specified geometry
and do not establish general recovery of discrepancy hyperparameters.

Eight new test cases check lower, upper and interval constraints, a
ModulatedResidualKernel with unknown amplitude, joint density gradients,
conditioned latent prediction, prior exclusion, invalid covariances and
simulator calls. The external Metropolis test uses one chain, two warmup
steps and five draws with seed 0 solely to check integration and call
counts. No convergence claims. The architecture example passed.

Local checks passed with 463 tests and one skip (sbi installed).
The 38 warnings from existing tests cover short SBI training and flow
limitations, GP scaling and transforms, qEI numerics and 1e-8 Cholesky
jitter in posterior sensitivity. The new calibration tests emitted no
warnings. Ruff lint and format and the documentation-links.yml checks
passed. No full local suite, CUDA, notebook execution or multi-seed
recovery study. Phase 14 covers dynamic inverse problems.

[PR #2303](https://github.com/tanakakao/robotorchan/pull/2303) includes
documentation commit `ef42207e5`. Remote checks at `0842c86b2` finished
with 43 successes and one skip.

## Phase 14 evidence

Baseline `7a3fb1cc5be1b5b23e8f72b873ac87fc0296e629`. Implementation,
tests and [executable comparison](../../../benchmarks/temporal/inverse.py)
in `89813a82d`. The [trajectory contract](architecture.md#dynamic-inverse-problems)
adds StateSpaceNoise to InversePosterior. The existing
multivariate_kalman_filter accepts initial_moments at the first timestamp
and nonstationary PhysicalLinearDynamics. Both dynamics implementations
retain their own discretization. The covariance validator now lives
beside the shared Van Loan primitive. The scalar filter keeps its
strictly earlier chunk contract.

The existing KalmanResult and kalman_smoother supply conditional state
moments. Reuse the inverse event mask, priors and MAP and SMC routines,
calibration_laplace and the benchmark bootstrap. No new filter, temporal
GP, acquisition, sampler or dependency. PhysicalLinearDynamics.joint_moments
provides a dense check for multiple channels. Functional GP covariance
remains available for dense emulator integration. Particle filtering and
nonlinear assimilation have different inference assumptions.

```bash
OMP_NUM_THREADS=1 pytest -q -rs tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/temporal/test_{state_space,state_space_model,multivariate_state,multivariate_state_model,coregionalization,online,observation_noise,colored_noise_model,robust_filter_replicates,particle_filter,temporal_active}.py tests/physics/test_{physical_state_space,physics_cross_phase_integration,assimilation,physical_temporal,physics_calibration}.py tests/acquisition/test_parameter_design.py tests/uq/test_posterior_sensitivity.py
OMP_NUM_THREADS=1 python benchmarks/temporal/inverse.py
```

### Initial uncertainty and temporal dependence

The [protocol](benchmark-plan.md#phase-14-numerical-comparison) fixes a
Brownian residual and an unknown constant level. All 200 paired datasets
(seeds 3000–3199) completed on CPU float64, Xeon Platinum 8573C, Python
3.12.14, torch 2.15.0+cpu, BoTorch 0.18.1, GPyTorch 1.15.2 and SciPy
1.18.1. No fitting, jitter or simulator training. Every method used 600
level evaluations. The joint smoother used another 200 conditional
evaluations. Simulation, inference and reference checks took 12.01 s
excluding bootstrap summaries. Peak process RSS was 580420 KiB.
The script writes JSON Lines to stdout.

For retained times u the dense latent covariance is
0.36 + 0.12 min(u_i, u_j). Add 0.04 to the diagonal once. The maximum
absolute innovation log likelihood error against this Gaussian reference
was 1.07e-14. Absolute errors in posterior level mean and variance were
at most 2.27e-14 and 1.84e-15. For smoothing the initial state at a
fixed level of zero the corresponding errors were below 9e-16 and 7e-17.

| Model | Mean absolute level mean error | Posterior variance | 90% coverage (Wilson 95%) | Rank counts in ten bins |
| --- | ---: | ---: | --- | --- |
| Joint | 5.82e-16 | 0.274833 | 183/200 (0.868–0.946) | 17,20,23,26,12,19,19,23,22,19 |
| Fixed initial state | 0.249804 | 0.018639 | 48/200 (0.186–0.304) | 81,2,3,7,4,6,3,7,7,80 |
| Diagonal | 0.235322 | 0.075358 | 102/200 (0.441–0.578) | 59,11,7,15,7,10,6,8,16,61 |

Each dataset used 99 independent Gaussian draws with common random
numbers across methods. Paired joint minus fixed and joint minus diagonal
coverage differences were 0.675 [0.610, 0.740] and 0.405 [0.335, 0.475].
Absolute mean error differences were -0.2498 [-0.2774, -0.2230] and
-0.2353 [-0.2605, -0.2110] (95% percentile bootstrap, 10000 resamples,
seed 4000). The initial state and level share an additive direction.
Fixing that state or discarding the temporal correlations produced
overconfident intervals under this data-generating law. This does not
imply a universal direction of error for other dynamics.

Local checks passed with 315 tests and one skip (sbi installed).
The 20 warnings cover existing short SBI training and flow limitations,
GP scaling and 1e-8 Cholesky jitter in posterior sensitivity. Five new
tests include missing first and intermediate rows, masked finite values,
irregular times, partial channels, parameter gradients, stationary and
nonstationary priors, initial-state smoothing, MAP and Laplace. A
single-reading SMC smoke check uses 32 particles, one move per stage
and seed 0 for integration only. Ruff lint and format, the architecture
example and documentation-links.yml checks passed. No full local suite,
CUDA, notebook execution or nonlinear filtering benchmark. Phase 15
covers multi-fidelity inversion.

[PR #2304](https://github.com/tanakakao/robotorchan/pull/2304) includes
documentation commit `a05daf40f`. Remote checks at `4e8dc1e1a` finished
with 43 successes and one skip.

## Phase 15 evidence

Baseline `f513c11974b4d4e92a791448eab76a8a1b3fb4be`. Implementation,
tests and [executable comparison](../../../benchmarks/active_learning/inverse_multifidelity.py)
in `10558b450`. The [multi-fidelity contract](architecture.md#multi-fidelity-inversion)
adds optional target_fidelities to BoTorchForward and
make_functional_inverse_posterior. Reuse normalize_feature_dims and
BoTorch project_to_target_fidelity to insert structural columns.
Phase 8 integrates the target latent covariance. Phase 9 projects the
reference designs while preserving physical posterior weights and
actual candidate fidelities. Phase 12 still appends the observation
coordinate last. No new GP, likelihood, acquisition or dependency.

The physical calibration API already supports a hierarchical discrepancy
for a physical mean. Its discrepancy has a different role from uncertainty
about the simulator response at target fidelity. Fixed-target projection
also leaves temporal forecasting and UQ unchanged. For design, reuse
qFunctionalVariance, ExperimentalDesignCost and CostBudget. Native
multi-fidelity KG optimizes a terminal decision value. Here the design
criterion is posterior-weighted reduction in target simulator variance.

```bash
OMP_NUM_THREADS=1 pytest -q -rs tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/models/standard/test_{single_task_multi_fidelity_gp,mixed_multi_fidelity,multi_fidelity_sampling,phase7_multifidelity_kernel_reference}.py tests/acquisition/test_{multifidelity_cost_aware,bayesian_information}.py tests/functional/test_functional_{al,multifidelity,output_gp}.py tests/physics/test_{physics_multifidelity,physics_nonlinear_fidelity,external_solver_fidelity}.py tests/workflow/test_{cost_budget,mfkg_cost_budget_loop}.py tests/benchmarks/test_benchmark_multifidelity_problems.py
OMP_NUM_THREADS=1 python benchmarks/active_learning/inverse_multifidelity.py --budget 100 --seeds {1000..1019}
```

Local tests passed with 308 successes and one skip (sbi installed).
Ten warnings concern existing short SBI training and flow limitations,
BoTorch standardization and qEI numerics. Six new cases exercise native
and wrapped GPs, high-fidelity likelihoods and gradients, multiple fixed
columns, cross-fidelity reduction and affordable actions, masked curves
and invalid targets. The usage example passed.

### Equal-cost comparison

CPU float64 on Xeon Platinum 8573C, Python 3.12.14, torch 2.15.0+cpu,
BoTorch 0.18.1, GPyTorch 1.15.2. The script emits JSON Lines under
the [fixed protocol](benchmark-plan.md#phase-15-numerical-comparison).
It reuses multifidelity_oscillatory.evaluate_observation for training
and evaluate_cost for charges. The direct reference evaluates the
high-fidelity truth separately, outside the policy budgets. Fidelity
1 costs 1 and fidelity 2/3 costs 0.5. All policies start with the same
ten high calls per seed. The simulator is deterministic. The GP assumes
a fixed training variance of 1e-5, separate from measurement variance
0.0004. Hyperparameters stay at initialization.

Seed 0 preflight failed direct integration tolerance on the mass below
0.5 at 2049 versus 4097 nodes. The next refinement passed before paired
evaluation. Direct high-fidelity mean, variance and mass below 0.5 were
0.65898672, 0.02349500 and 0.20365982. Absolute changes on doubling
from 4096 to 8192 subintervals were below 3.85e-9, 1.01e-9 and 6.56e-8.

All 20 paired seeds (1000–1019) completed all five policies at the four
checkpoints. No unused cost or failed evaluations. All 800 surrogate
summaries (integrated and plug-in) met refinement tolerance at 8193
nodes. In total the comparison used 11538 charged simulator evaluations
and 6788400 surrogate likelihood evaluations including IVR references.
The direct grid used 8193 truth values per run, repeated for each policy
and seed outside the training budget. Peak process RSS was 551808 KiB.
Elapsed time including imports and summaries was 533.45 s. Local tests
ran concurrently during part of the comparison.

Mean absolute errors over seeds for the integrated likelihood follow.
The final column measures error in P(theta < 0.5). H and L are average
cumulative high and low calls. Both IVR policies gave identical results.

| Budget | Policy | H | L | Mean error | Variance error | Mass error |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | Shared initial design | 10 | 0 | 0.017820 | 0.006078 | 0.08818 |
| 25 | High Sobol | 25 | 0 | 0.017517 | 0.005607 | 0.11396 |
| 25 | Mixed Sobol | 17 | 16 | 0.014422 | 0.005492 | 0.10189 |
| 25 | Random | 19.50 | 11.00 | 0.012124 | 0.005102 | 0.08493 |
| 25 | Both IVR policies | 25 | 0 | 0.012272 | 0.006799 | 0.09922 |
| 50 | High Sobol | 50 | 0 | 0.012900 | 0.005228 | 0.10151 |
| 50 | Mixed Sobol | 30 | 40 | 0.014338 | 0.005096 | 0.10156 |
| 50 | Random | 35.65 | 28.70 | 0.013376 | 0.004388 | 0.08851 |
| 50 | Both IVR policies | 50 | 0 | 0.008223 | 0.005013 | 0.07027 |
| 100 | High Sobol | 100 | 0 | 0.013762 | 0.004774 | 0.09753 |
| 100 | Mixed Sobol | 55 | 90 | 0.013486 | 0.004875 | 0.09909 |
| 100 | Random | 68.10 | 63.80 | 0.014010 | 0.004215 | 0.08867 |
| 100 | Both IVR policies | 100 | 0 | 0.012230 | 0.004921 | 0.07068 |

At cost 100 the plug-in IVR errors were 0.012234, 0.004920 and
0.07074, close to the integrated results. Cost-aware IVR minus high
Sobol paired differences in integrated absolute error were -0.001532
[-0.003054, 0.000050] for mean, +0.000147 [-0.000016, 0.000312] for
variance and -0.026855 [-0.030294, -0.023481] for mass. These are
pointwise 95% bootstrap intervals with 10000 resamples and seed 4000.
Random allocation yielded lower variance error than cost-aware IVR
by 0.000706 [0.000056, 0.001381].

Cost-aware IVR never selected the cheaper fidelity. It spent an average
6.66 s on acquisition per run versus 3.27 s for high-only IVR at cost
100. Its simulation, GP construction and inference times averaged
0.058, 2.50 and 1.75 s respectively. Mixed Sobol used 55 high and 90
low calls for the same budget, with slightly smaller mean error than
high Sobol and larger variance and mass errors. This fixed biased
simulator and fixed kernel provide no evidence of a general advantage
from lower fidelity. The comparison does not estimate calibration
across repeated observations, predictive scores or MMD.

Ruff lint and format and the documentation-links.yml checks passed.
No full local suite, notebook execution or CUDA. Phase 16 covers
high-dimensional identifiability.

[PR #2305](https://github.com/tanakakao/robotorchan/pull/2305) includes
documentation commit `a63081ccc`.
Merged at `4b5206a33` with 43 successful checks and one skip.

## Phase 16 evidence

Baseline `4b5206a331a2e265e2b232c624b2de244f9402f6`. Implementation
`085e6e671` adds [inverse_identifiability](architecture.md#high-dimensional-identifiability)
and its inverse namespace export. Calibration retains its original defaults
and result type. The new path requests a thin SVD and strict autograd.
InverseProblem shares observation indices and InversePosterior shares
full covariance validation and subsetting with the diagnostic.

- Reuse FunctionalBasis for coefficient decoding, including in the
  SingleTaskGP input map. Cross-check the resulting sensitivity against
  local_sensitivity finite differences. Physics-informed means and
  temporal trajectories can use the same observed-mean interface if
  differentiable. No dense approximation of StateSpaceNoise is implicit.
- Reuse calibration_prior_sensitivity for full MAP refits and
  gaussian_parameter_posterior_covariance for the independent linear
  design update. calibration_posterior_sensitivity remains available
  for refitting draws. UQ propagation and Sobol analyses address output
  variation under a specified input law. Neither supplies this local
  rank or resolves ambiguity under correlated posterior inputs.
- No additional transform, sampler, model registration, dependency or
  notebook. The [tests](../../../tests/inverse/test_inverse_identifiability.py)
  exercise a masked 1024-column Jacobian, correlations, the legacy null
  space, tolerance, prior dependence, nonlinear modes, a BoTorch gradient
  and invalid or disconnected inputs.

```bash
OMP_NUM_THREADS=1 pytest -q -rs tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/physics/test_*calibration*.py tests/physics/test_inverse_linear_gaussian.py tests/functional/test_functional_basis.py tests/uq/test_local_sensitivity.py tests/acquisition/test_parameter_design.py
OMP_NUM_THREADS=1 python benchmarks/high_dimensional/inverse_identifiability.py
```

The [benchmark](../../../benchmarks/high_dimensional/inverse_identifiability.py)
emits JSON Lines using the [fixed protocol](benchmark-plan.md#phase-16-identifiability-checks).
CPU float64, Python 3.12.14, torch 2.15.0+cpu, BoTorch 0.18.1,
GPyTorch 1.15.2 and arviz-stats 1.4.0. Development seed 0 preceded
the 20 evaluation seeds. All observations are synthetic.

For the 256-node field, the design rows are the constant and signed
half-contrast divided by 16. Noise variances are 1 and 0.25 and data are
(1, -1.25). The whitened singular values were 2 and 1, with rank 2.
Changing only the prior center on an alternating unit vector from
-1 to +1 moved its MAP projection from -0.999994 to +0.999994.
Fixing that direction reduced its variance from 1 to 0. The reduced
Laplace covariance matched the projected design update to Frobenius
error 1.02e-15.

With 100 iterations allowed, default L-BFGS missed the elementwise
tolerance for both full fits and the reduced fit. Euclidean errors were
8.39e-6 in both full fits and 9.36e-6 in reduced coordinates. Gradient
norms were 1.56e-5 and 4.61e-5 respectively. One separately reported
Newton correction reduced errors to 3.25e-16 and 1.07e-15. This uses
the exact curvature of this linear Gaussian problem. The complete
linear check counted 34 forward rows including diagnostics.

For the squared response, both MAP branches at ±0.997497 had full
local rank and gradient norm 1.55e-6. Quadrature gave mean within
5e-18 of zero, variance 0.98989545 and positive mass 0.5. The largest
change on refinement was 1.11e-16. The two grids, fits and local
diagnostics used 12304 forward rows.

With seeds 1000–1019, calibration random walks used 2564 forward rows
per seed, including four initial states, 128 warmup and 512 retained
draws per chain. Proposal SD was 0.1. Mean retained acceptance was
0.498 (range 0.441–0.561). All 20 runs completed and **none of 80
chains visited both signs** after warmup. Two starts per sign forced
pooled positive mass 0.5 despite failed mixing. Rank split R-hat ranged
from 1.735 to 1.755, bulk ESS 6.18–6.28 and tail ESS 128–499.
Divergences do not apply to this random walk. Signed errors averaged
-0.0000772 for the mean and +0.002172 for the variance, with replicate
standard errors 0.000424 and 0.000927. This experiment measures
failure to mix under these starts, with no evidence of convergence.

The final run took 213.94 s including imports with peak process RSS
582216 KiB. Other local checks ran concurrently. Local pytest reported
255 passes, one skip (sbi installed) and seven warnings from short SBI
training, flow limitations and BoTorch standardization. The architecture
example passed. No full local suite, CUDA or notebook execution.
Phase 17 covers sequential inference and experimental design.

Ruff lint and format, git diff --check and the documentation-links.yml
checks passed.

[PR #2306](https://github.com/tanakakao/robotorchan/pull/2306) includes
documentation commit `d42bb340a`.
Merged at `0e0f211ee` with 43 successful checks and one skip.

## Phase 17 evidence

Baseline `0e0f211eeac522133e17e5856027da2815337cce`. Implementation
`b8ca33ec8` adds [GaussianInverseState](architecture.md#sequential-inference-and-design)
in inverse/sequential.py and the inverse namespace. The shared measurement
step in physics/data_assimilation/extended_kalman.py supplies the Joseph
update and checks for innovation overflow. The existing filter retains its
transition, masks and log likelihood. The [regression tests](../../../tests/inverse/test_inverse_sequential.py)
compare sequential conditioning against the joint InversePosterior,
gaussian_parameter_posterior_covariance and exact entropy reduction.
They cover partial replay, fresh replicates, correlated blocks, pending
costs, differentiability, precise observations and invalid inputs.

Reuse qGaussianParameterInformationGain, ExperimentalDesignCost and
CostBudget directly. Existing particle and finite hypothesis acquisitions
already support alternative likelihoods. Physical residual GP updates
condition on residuals for a fixed baseline. Temporal filters propagate
latent states. Functional GP predictions can correlate measurements across
locations. None justify updating a static Gaussian belief with marginal
likelihoods for dependent batches. Posterior propagation and sensitivity
analysis can use the returned MultivariateNormal without a new UQ layer.
No new GP, acquisition, registration, dependency or notebook.

```bash
OMP_NUM_THREADS=1 pytest -q -rs tests/inverse tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/physics/test_{assimilation,physics_calibration,inverse_linear_gaussian}.py tests/acquisition/test_{parameter_design,particle_information,bayesian_information}.py tests/workflow/test_cost_budget.py tests/temporal/test_multivariate_state.py
OMP_NUM_THREADS=1 python benchmarks/active_learning/inverse_sequential.py --budget 100 --seeds 0
OMP_NUM_THREADS=1 python benchmarks/active_learning/inverse_sequential.py --budget 100 --seeds {1000..1019} --calibration
```

The [JSON Lines benchmark](../../../benchmarks/active_learning/inverse_sequential.py)
uses the [Phase 17 protocol](benchmark-plan.md#phase-17-sequential-design-protocol).
CPU float64, Python 3.12.14, torch 2.15.0+cpu, BoTorch 0.18.1,
GPyTorch 1.15.2 and SciPy 1.18.1. The comparison completed all 20
paired seeds and 240 checkpoints with zero unused budget. Across 4608
synthetic measurements, the largest checkpoint errors against joint
conditioning were 3.14e-15 for the mean, 7.38e-17 for covariance and
3.55e-15 nats for cumulative information. Analytic reference operations
and one independent test reading per seed are outside the design budget.

Means over seeds follow. Error is Euclidean distance from the posterior
mean to the true parameters. Log score is the predictive log density
at a held-out noisy reading at x = 0.9. Coverage counts are per marginal
90% interval for intercept and slope, each out of 20. Rate maximizes
one-step information per cost among affordable locations.

| Cost | Policy | Calls | Nats | Error | Log score | Coverage |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | Random | 8.1 | 2.9315 | 0.3767 | -0.8473 | 18, 16 |
| 10 | EIG | 6 | 3.0817 | 0.2586 | -0.7659 | 20, 18 |
| 10 | Rate | 10 | 3.3205 | 0.2756 | -0.7864 | 18, 17 |
| 25 | Random | 19.5 | 3.8621 | 0.2053 | -0.7282 | 14, 19 |
| 25 | EIG | 14 | 3.9668 | 0.2011 | -0.7348 | 15, 17 |
| 25 | Rate | 25 | 4.2432 | 0.1900 | -0.7715 | 15, 16 |
| 50 | Random | 39.15 | 4.5479 | 0.1405 | -0.7419 | 17, 20 |
| 50 | EIG | 27 | 4.6427 | 0.1389 | -0.6792 | 16, 19 |
| 50 | Rate | 50 | 4.9394 | 0.1161 | -0.7510 | 16, 18 |
| 100 | Random | 78.4 | 5.2374 | 0.1006 | -0.8200 | 20, 17 |
| 100 | EIG | 52 | 5.3175 | 0.0884 | -0.7046 | 17, 19 |
| 100 | Rate | 100 | 5.6337 | 0.0729 | -0.8087 | 20, 15 |

At cost 100, rate minus random gave +0.3963 [0.3864, 0.4056] nats,
-0.0276 [-0.0553, -0.0005] parameter error and +0.0113 [-0.1042,
0.1467] log score. Rate minus EIG gave a deterministic +0.3161 nats,
-0.0155 [-0.0412, 0.0115] error and **lower predictive log score**
by 0.1041 [0.0036, 0.2088]. Intervals are pointwise paired 95%
bootstrap intervals (10000 resamples, seed 4000). Both greedy design
sequences are outcome-independent here. Rate used only cheap locations.
Greater parameter information did not guarantee better prediction near
the expensive boundary or a significant error improvement over EIG.

Separately, seeds 3000–3199 generated 200 datasets at cost 10
(2000 additional rate measurements). With 99 independent slope draws
per dataset using seed plus 10000, ten rank counts were
[20, 19, 17, 21, 27, 13, 11, 25, 27, 20]. Central ranks 5–94
covered 184/200 with Wilson 95% interval [0.8740, 0.9502].

Final run including imports and calibration took 53.33 s, peak process RSS
506172 KiB with other local checks running. Mean cumulative selection,
simulation and update seconds at cost 100 were (0.094, 0.0055, 0.151)
for random, (0.124, 0.0048, 0.087) for EIG and (0.267, 0.0106, 0.191)
for rate. Selection includes cost checks and acquisition construction.
Separate verification of selected EIG and joint references is excluded.

Local pytest reported 309 passes, one skip (sbi installed) and six
existing warnings about short training and one-dimensional flow limits.
Ruff lint and format, git diff --check, the documentation-links.yml
checks and the architecture example passed. No full local suite, CUDA
or notebook execution. Phase 18 covers discovery and workflow.

[PR #2307](https://github.com/tanakakao/robotorchan/pull/2307) includes
documentation commit `bb0ceb37f`.
Merged at `40838b23c` with 43 successful checks and one skip.

## Phase 18 evidence

Baseline `40838b23cabcc8894689fcfc8bd0da5acf85b0d4`. Implementation
`8b13fc570` adds four construction contracts and ten deferred analysis
contracts to configuration.py. The [Stage 0 examples and boundaries](architecture.md#discovery-and-workflow)
list each supported type. Discovery uses those same contracts and native
signatures for the three inverse kinds and all 27 configured analyses.
Reproducibility records optional package versions without importing
training or sampling backends. No changes to the numerical algorithms,
Study, candidate selection, native model or acquisition registries,
dependencies or notebooks.

- Reuse the existing analysis dispatch used for calibration, propagation
  and sensitivity. ProblemSpec addresses BO compatibility. InverseProblem
  represents one fixed event. Each remains a distinct configuration kind.
- BoTorchForward composes with the existing model contracts. Use runtime
  references for fitted models, physical simulators and functional
  adapters. The trajectory test binds a StateSpaceNoise and checks its
  Kalman likelihood. Gaussian design and cost acquisitions retain their
  existing contracts. A live GaussianInverseState keeps the replay guard
  for real observations outside the portable descriptor.
- The [configuration tests](../../../tests/workflow/test_configuration_inverse.py)
  exercise references, digest changes, wire errors, typed bindings, method
  enums, native validation, explicit execution and rejection of invalid
  Study and workflow selections. Arbitrary callbacks and posterior
  samples are outside JSON persistence.

```bash
OMP_NUM_THREADS=1 pytest -q -rs tests/inverse tests/workflow tests/test_import_boundaries.py tests/test_public_namespace_contracts.py tests/physics/test_inverse_linear_gaussian.py tests/acquisition/test_parameter_design.py tests/uq/test_propagation.py
OMP_NUM_THREADS=1 python -m pytest -qs tests/workflow/test_configuration_inverse.py
```

The [parity checks](benchmark-plan.md#phase-18-configuration-parity)
used Python 3.12.14 on Linux x86_64, torch 2.15.0+cpu, BoTorch 0.18.1
and SciPy 1.18.1. The JSON-only scalar MAP prototype gave 0.8 with four
forward evaluations and projected gradient norm 2.22e-16. The configured
GP reproduced the native latent mean, variance and measurement likelihood.
With seeds 1000–1019 and 128 particles, SMC made 12800 forward evaluations
per route. Particles, weights, temperatures, stage weights, ESS, resampling
flags and acceptance rates matched exactly in all pairs. The CPU torch RNG
state was unchanged. The likelihood-free comparisons used seed 7, 128
ABC proposals and 64 synthetic likelihood replicates. These checks address
dispatch and replay. They add no posterior accuracy or timing claims.

The core environment (GPyTorch 1.16) passed all 15 inverse configuration
tests with pyro-ppl, arviz-stats and sbi absent. Discovery and construction
worked and invocation raised the expected extra-specific ImportError.
The extended environment used GPyTorch 1.15.2, pyro-ppl 1.9.3,
arviz-stats 1.4.0 and sbi 0.28.1. Optional smoke checks included HMC
with one chain, seed 1, eight warmup and eight retained draws, ArviZ on
two 32-draw chains and SNPE with seed 1 and 128 simulations for one
epoch. Short training did not converge. The one-dimensional flow family
is limited to Gaussian conditionals. No mixing or neural quality claim
follows from dispatch checks.

The extended suite passed 644 tests, with one skip (sbi installed)
and 51 warnings including SBI training limits, input scaling and
acquisition numerics. As an external check, jsonschema 4.26.0
Draft202012Validator.check_schema accepted the exported MAP schema
with 551 definitions. Validation accepted nested MAP and representative
HMC and SNLE requests and rejected a problem in the posterior slot
and invalid method names. The architecture example, Ruff lint and
format, git diff --check and documentation-links.yml checks passed.
No full local suite, CUDA or notebook execution. Phase 19 covers
visualization and benchmarks.

[PR #2308](https://github.com/tanakakao/robotorchan/pull/2308) includes
documentation commit `bff6fee06`. Merged as `cc4ec0c61` after 43 successful checks and one skip.

## Phase 19 evidence

Baseline `fe052b654c49143622864d22238ab15938a9044a` includes Phase 18 and
the GP grouping changes. Commit `adfb35c08` extends visualization/_physics.py
and adds visualization/_inverse.py with six exports in visualization/__init__.py.
See [the reuse audit](architecture.md#posterior-visualization-and-benchmarks)
and [Japanese guide](../../guide/visualization.md). No inference, BoTorch,
configuration, mandatory dependency or Study changes.

The seed 0 prototype used GaussianInverseState and sample_rejection_abc.
The narrow full-vector run accepted 8264 of 524288 proposals. Its first
2048 pairs averaged (0.5383, 0.7488) against (0.5385, 0.7692) analytically.
The [frozen protocol](benchmark-plan.md#phase-19-visualization-and-likelihood-free-artifacts)
defines score order, reference draws, pairing, budgets, shortfalls
and the separate calibration experiment. The metric in benchmarks/inverse.py
uses pairwise distances without within-sample diagonals.

Run from the repository root with the visualization extras installed.
The benchmark README documents the smoke command. The Python 3.11
visualization step in .github/workflows/ci.yml now also checks and uploads
the inverse-posterior-pilot artifact.

```bash
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
python benchmarks/uq/inverse_posterior.py --output /tmp/p19smoke
python benchmarks/ci_validation/inverse_posterior.py /tmp/p19smoke
python benchmarks/uq/inverse_posterior.py --research --output /tmp/ip19research
python benchmarks/ci_validation/inverse_posterior.py /tmp/ip19research
pytest -q -rs tests/inverse tests/visualization tests/test_import_boundaries.py \
  tests/test_public_namespace_contracts.py tests/benchmarks/test_inverse*.py \
  tests/benchmarks/test_empirical_anytime_visualization.py \
  tests/physics/test_*calibration*.py tests/uq/test_propagation.py
ruff check .
ruff format --check .
git diff --check origin/main
```

Smoke seeds 0–2 completed nine runs and three rank checks. The validator
also rejected local copies with an infinite rate, duplicate or missing
runs, empty rank file and a changed summary mean. Plot review covered both
first seeds. A single observation uses quantile markers because an isolated
line vertex and a zero-width band can disappear.

### Research results

All 60 comparisons completed on CPU float64. Seeds 1000–1019 used
identical proposal and noise streams across methods within each seed.
Each method made 524288 simulator calls per seed, 31457280 calls total.
The analytic posterior agreed with the precision solve. The joint
held-out reference log density was -2.24410. Entries after acceptance
are between-seed means ± Monte Carlo standard errors.

| ABC input and radius | Acceptance | Mean error | Covariance error | Squared MMD | Held-out log density |
| --- | --- | --- | --- | --- | --- |
| Full 0.4 | 1.556% | 0.01965 ± 0.00179 | 0.02100 ± 0.00159 | 0.000028 ± 0.000069 | -2.24710 ± 0.00118 |
| Full 1.2 | 13.372% | 0.10854 ± 0.00337 | 0.11810 ± 0.00355 | 0.005320 ± 0.000293 | -2.28020 ± 0.00176 |
| Mean 0.4 | 18.427% | 0.61256 ± 0.00638 | 0.52067 ± 0.00696 | 0.089030 ± 0.001636 | -2.34473 ± 0.00211 |

Fourteen narrow squared MMD estimates were negative and retained.
Wider tolerance improved acceptance at the cost of accuracy in this
example. The mean summary discards the contrast identifying slope.
Paired log-score changes against narrow full ABC were -0.03310
(95% bootstrap interval -0.03726 to -0.02891) and -0.09763
(-0.10311 to -0.09179), respectively. The fixed holdout measures
agreement at one pair of readings. These comparisons do not establish
general method rankings or validate neural training or surrogate design.

Of 200 additional datasets (13107200 simulator calls), 12 had fewer
than 99 accepts. Their seeds were 3008, 3019, 3030, 3031, 3070, 3094,
3118, 3124, 3127, 3132, 3139 and 3152. The ten slope rank counts were
17, 20, 18, 19, 24, 13, 18, 23, 24, 12. Nominal 90% coverage among
completed datasets was 173/188 (92.02%, Wilson 95% interval 87.25–95.11%).
Selection by acceptance may bias this conditional result. The separate
512-particle diagnostic (seed 7000, 2560 evaluations) resampled at
temperatures 0.22539 and 0.65301 with ESS 409.6 both times, move acceptance
0.714 and 0.429 and final ESS 471.14 at unit temperature. Final mass was 1.

The research run used Linux x86_64, Xeon Platinum 8573C, one torch thread,
Python 3.12.14, torch 2.15.0+cpu, BoTorch 0.18.1, GPyTorch 1.15.2,
SciPy 1.18.1 and Matplotlib 3.11.2. With concurrent tests the process
recorded 275.81 s and peak RSS 660.7 MiB. The 60 fixed-observation
runs spent 20.67 s in simulation and 48.16 s in remaining ABC work.
Scoring, plotting, diagnostics and calibration contribute to total time.
No fitting or acquisition. The CLI writes raw.jsonl, ranks.jsonl,
summary.json, provenance.json and posterior.png. The standalone validator
passed for both sizes. Generated outputs stay outside git.

The extended suite passed 410 tests with one skip (sbi installed) and
11 warnings including short neural fits, GP scaling and acquisition
numerics. New tests live in tests/visualization/test_inverse_visualization.py
and tests/benchmarks/test_inverse_metrics.py. In a core environment,
running just these files gave 32 passes and two optional renderer skips.
The extended run covered Matplotlib and Plotly 7.3. The Japanese example,
Ruff, diff checks and documentation-links.yml checks passed. No local
full suite, CUDA run or notebook execution. Phase 20 covers the final
documentation and regression audit.

[PR #2309](https://github.com/tanakakao/robotorchan/pull/2309) includes
documentation commit `2de7e4539`. Merged as `d8e25e7dd` after 44 successful checks and one manual skip.

## Phase 20 evidence

Start from main `d8e25e7dd75f13e5eec6d0e5bfcb8b3839103088`. The PR and
merge column above was checked against the 19 merged inverse branches
on GitHub and each merge was verified as an ancestor of this baseline.
Commit `6dcb75d95` adds [Theory 38](../../theory/38_inverse_problems.md),
[Guide 38](../../guide/38_inverse_problems.md), three default notebooks and
the migration regression. It updates the notebook runner and examples
index, documentation inventory, installation and calibration guidance,
README navigation, changelog and specialist export coverage. This audit
also updates the development plan, architecture navigation and ledger.
No production API, dependency, registry or optimizer change.

### Public surface and migration

All 27 names in robotorchan.inverse.__all__ resolved to their defining
objects in 14 modules. The existing specialist inventory test now checks
Guide 38 against this export list. In a core-only interpreter the inverse
and discovery imports loaded none of Pyro, ArviZ Stats, sbi, pyplot or
Plotly. Intersecting list_components with these exports returned ten
deferred analyses, two forward components, one problem and one posterior.
The remaining 13 exports are native results, state, noise or composition
helpers. The inverse-specific configuration test checks native signatures
separately from the general model and optimizer audit. No Study integration
is implied by discovery.

[Calibration migration](../../../tests/inverse/test_inverse_migration.py)
compares a masked linear inverse problem with an existing GaussianCalibration
on just the retained observations. A fixed correlated discrepancy, unequal
noise variances and a correlated prior exercise different covariance roles.
The log likelihood, log target and gradients agree at both starts. Physical
MAP agrees with GaussianInverseState within absolute and relative tolerances
of 1e-5. The calibration Laplace covariance agrees with exact conditioning.
This equivalence is limited to the fixed covariance example. Retain the
calibration API for joint discrepancy inference and conditional prediction.

### Executable examples

The examples run independently with the examples extra. Seeds are fixed
near the imports. CPU float64 smoke checks used Python 3.12.14,
torch 2.15.0+cpu, BoTorch 0.18.1, GPyTorch 1.15.2, Matplotlib 3.11.2,
nbclient 0.11.0 and nbformat 5.11.1.

| Notebook | Result and interpretation |
| --- | --- |
| [114](../../../examples/notebooks/114_inverse_gaussian.ipynb), seed 114 | Least squares (0.6667, 1.3333), MAP (0.5385, 0.7692), exact mean (7/13, 10/13). The 4096 weighted SMC particles gave (0.5284, 0.7769) with final stage ESS 3699.0 after 20480 evaluations. |
| [115](../../../examples/notebooks/115_inverse_active.ipynb), seed 115 | Five initial simulator evaluations and one additional point at 0.77571. Plug-in and integrated left masses 0.5081 and 0.5322. Predicted and realized weighted variance reductions both 0.00846286 at fixed hyperparameters. |
| [116](../../../examples/notebooks/116_inverse_sbi.ipynb), seed 116 | From 32768 proposals per setting, the mean summary retained 1558 and 12017 at radii 0.1 and 0.8. Means were 0.6841 and 0.5757 against 2/3. The first reading alone retained 1887 at 0.1 with mean -0.0131. With 1024 replicates at theta 0.5, synthetic log scores at seeds 116 and 117 were -0.7961 and -0.8080 against -0.8224. |

An early grid prototype called the single-vector target with a batch
and correctly failed validation. Notebook 115 now uses the batched physical
log likelihood and the prior on interior grid points. The first sandboxed
runner could not open kernel sockets. All three notebooks passed in fresh
kernels after local socket access was allowed. Existing notebook ID warnings
and a local kernel transport warning did not affect execution. The three
new notebooks have cell IDs and no stored execution outputs.

### Regression and reproducibility

From the checkout root, the following checks passed. The first pytest
group in the extended environment had 285 passes, one core-only skip and
nine warnings including short SBI training and GP input scaling. The
second group had 27 passes. Repeating the third group in a separate core
environment without the sampling, neural or visualization extras gave
18 passes including the absent-backend check. Groups overlap.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python examples/run_notebooks.py --timeout 300 --only 114_inverse_gaussian.ipynb \
  --only 115_inverse_active.ipynb --only 116_inverse_sbi.ipynb
pytest -q -rs tests/inverse tests/workflow/test_configuration_inverse.py \
  tests/test_import_boundaries.py tests/test_public_namespace_contracts.py \
  tests/physics/test_*calibration*.py tests/visualization/test_inverse_visualization.py \
  tests/benchmarks/test_inverse_metrics.py
pytest -q -rs tests/docs/test_documentation_entrypoints.py \
  tests/physics/test_inverse_linear_gaussian.py tests/test_repository_layout.py
python -m pytest -q -rs tests/inverse/test_inverse_migration.py \
  tests/inverse/test_inverse_neural.py::test_optional_backend_absent \
  tests/workflow/test_configuration_inverse.py \
  tests/docs/test_documentation_entrypoints.py::test_specialist_public_exports_are_documented
python scripts/check_notebook_schema.py
python scripts/generate_model_coverage.py --check
python scripts/audit_notebook_model_candidates.py --check
python scripts/audit_model_api.py --include-evidence-summary --check-documentation-paths
python scripts/audit_notebook_pipeline.py --api-review --output /tmp/ip20-api.csv
python scripts/audit_configuration.py --output /tmp/ip20-config.json
ruff check .
ruff format --check .
git diff --check origin/main
```

All 157 notebook files passed schema validation. The static pipeline
inventory found no invalid code cells in the new examples. The model
candidate audit reported 86 static pipelines and 57 partial entries.
Execution evidence for the new examples comes from the runner.
The documentation-links.yml checks cover local links, anchors, guide
quality, implementation mapping, ownership boundaries and inventory.

### Limits across the reference suite

The phase links in the ledger above identify the reproducible commands
and configurations. Earlier comparisons are historical evidence unless
explicitly replayed here.

| Reference | Evidence and limit |
| --- | --- |
| Linear Gaussian and rank deficient | Phases 1–6 and 16. A prior can supply posterior curvature in an unobserved direction. The diagonal variational approximation loses covariance. |
| Nonlinear and bimodal | Phases 7–9 and 16. Integration did not always improve moment error. At budget 100, random and Sobol designs had smaller left-mode mass error than weighted variance reduction. The random walk in Phase 16 failed to mix despite balanced pooled mass. |
| Stochastic simulator | Phases 10, 11 and 19. ABC results depend on summaries and tolerance. Of 60 neural fits, 44 reached the epoch cap without satisfying the validation stopping rule. The rank experiment for neural inference conditions on one trained fit per method. |
| Correlated curves and missing nodes | Phase 12 uses a single selected channel. General multichannel inversion and dependence between simulator and measurement errors remain outside this comparison. |
| Physical models and trajectories | Phases 13–14. Structural discrepancy can absorb a physical trend. Initial uncertainty and cross-time dependence affect likelihoods. No general nonlinear state filter is validated. |
| Fidelity and experiment selection | Phases 15 and 17. Cost-aware variance reduction never chose the cheap fidelity in the biased example. Information per cost and held-out prediction can favor different designs. |
| Integration | Phases 18–20 cover discovery, optional imports, native returns, plotting and executable documentation. General-purpose configuration replay does not restore external simulator state or acquired observations. |

The research pilot provides predictive scores and signed MMD for ABC.
It does not provide those metrics for every surrogate policy or neural
trainer. No CUDA validation, multi-round SBI or full local repository
run is claimed. Use the existing PR workflows for the full regression
matrix, notebook shards, benchmark groups and packaging checks. Review
those results before merging or making a release decision.

### Research replay

```bash
OMP_NUM_THREADS=1 MPLBACKEND=Agg python benchmarks/uq/inverse_posterior.py --research --output /tmp/ip20research
python benchmarks/ci_validation/inverse_posterior.py /tmp/ip20research
```

Repeated the [Phase 19 protocol](benchmark-plan.md#phase-19-visualization-and-likelihood-free-artifacts)
at `6dcb75d95` with the same Python, CPU, packages and one torch thread.
All 60 ABC runs completed. The 200 rank trials reproduced the same 12
shortfalls and 173/188 coverage among completed trials. Against the
retained Phase 19 run at `adfb35c08`, summary.json, ranks.jsonl and
posterior.png were byte-identical. All parsed raw.jsonl rows matched
after excluding simulation_seconds and inference_seconds. Provenance
was regenerated (67.47 s, peak RSS 715227136 bytes). Concurrent load
differs across runs. This is a reproducibility check in one environment.

[PR #2310](https://github.com/tanakakao/robotorchan/pull/2310) contains
audit commit `f4528abd9`. [Remote checks](https://github.com/tanakakao/robotorchan/pull/2310/checks)
were queued at submission. The PR records the final results.
