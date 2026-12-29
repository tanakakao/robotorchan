# Implementation status

Phase 1 evidence is limited to the checks below.
Baseline: 7d746d225b98e49787e0ea265db3b541a62973b1.

| Phase | Topic | Status | Evidence |
| --- | --- | --- | --- |
| 1 | Audit and prototype | In progress | [Reuse and numerical evidence](phase-1.md) |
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
comparisons were not run. Complete blocked primary-source checks before closing
the audit. Next technical work is Phase 2 shape and failure contracts.

[PR #2290](https://github.com/tanakakao/robotorchan/pull/2290) includes
protocol commit `1220f2219`. GitHub Actions pending verification at submission.
