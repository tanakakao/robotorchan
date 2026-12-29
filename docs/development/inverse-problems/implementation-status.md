# Implementation status

Phase 1 baseline and subsequent evidence are recorded below.
Baseline: 7d746d225b98e49787e0ea265db3b541a62973b1.

| Phase | Topic | Status | Evidence |
| --- | --- | --- | --- |
| 1 | Audit and prototype | Merged | [Reuse matrix](architecture.md#reuse-matrix) and [numerical evidence](#deterministic-smoke-evidence) |
| 2 | Problem contracts | Merged | [Contract](architecture.md#continuous-inverse-problems) and [tests](#phase-2-evidence) |
| 3 | Priors and likelihoods | Merged | [Target contract](architecture.md#priors-and-additive-observation-errors) and [tests](#phase-3-evidence) |
| 4 | Deterministic and MAP | Ready for review | [Estimators](architecture.md#multistart-estimation-in-physical-coordinates) and [tests](#phase-4-evidence) |
| 5 | Sampling | Not started | Pending |
| 6 | SMC and VI | Not started | Pending |
| 7 | GP forward surrogate | Not started | Pending |
| 8 | Uncertainty-aware inference | Not started | Pending |
| 9 | Active inverse inference | Not started | Pending |
| 10 | Likelihood-free inference | Not started | Pending |
| 11 | Neural SBI adapters | Not started | Pending |
| 12 | Functional inverse problems | Not started | Pending |
| 13 | Physics-informed inversion | Not started | Pending |
| 14 | Dynamic inverse problems | Not started | Pending |
| 15 | Multi-fidelity inversion | Not started | Pending |
| 16 | High-dimensional identifiability | Not started | Pending |
| 17 | Sequential inference and design | Not started | Pending |
| 18 | Discovery and workflow | Not started | Pending |
| 19 | Visualization and benchmarks | Not started | Pending |
| 20 | Documentation and final audit | Not started | Pending |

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
Remote CI pending at submission.
