# Implementation status

Phase 1 evidence is limited to the checks below.
Baseline: 7d746d225b98e49787e0ea265db3b541a62973b1.

| Phase | Topic | Status | Evidence |
| --- | --- | --- | --- |
| 1 | Audit and prototype | Ready for review | [Reuse matrix](architecture.md#reuse-matrix) and [numerical evidence](#deterministic-smoke-evidence) |
| 2 | Problem contracts | Not started | Pending |
| 3 | Priors and likelihoods | Not started | Pending |
| 4 | Deterministic and MAP | Not started | Pending |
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
passed locally, as did the following 26 tests. Remote rerun pending at push.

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
