# Benchmark and validation plan

## Reference suite

| Problem | Reference | Required comparison |
| --- | --- | --- |
| Linear Gaussian | Analytic posterior mean/covariance | MAP, Laplace, MCMC, VI, SMC |
| Nonlinear 1D/2D | Converged numerical quadrature | Direct and surrogate posterior |
| Bimodal inverse map | Quadrature or validated reference | Mode coverage and mixing |
| Rank-deficient linear map | Analytic posterior | Identifiability and prior dependence |
| Correlated curve observations | Analytic Gaussian model | Joint vs diagonal covariance |
| Irregular functional data | Dense reference with observation operator | Masks and discretization |
| Stochastic simulator | Known likelihood where available | ABC/SBI vs direct inference |
| Dynamic system | Linear Gaussian state-space reference | Joint trajectory inference |
| Multi-fidelity biased simulator | High-fidelity reference | Equal-cost comparison |
| Sequential design | Analytic or converged information gain | Random vs informed design |

## Metrics and protocol

Report posterior mean/covariance error, Wasserstein distance or MMD with documented
estimator, credible interval coverage, posterior predictive scores, simulator calls,
wall time, memory and diagnostics. KL only when densities and direction are justified.
Use identical initial data, priors, budgets and paired seeds across methods.
Initial research budgets: 10/25/50/100 simulator evaluations and at least 20 paired
seeds where feasible; justify changes before examining results. Separate smoke tests
from research runs. Use independent reference draws and report Monte Carlo error.
For analytic deterministic float64 tests start with rtol 1e-6, atol 1e-8 where
conditioning permits; stochastic tolerances must follow reference uncertainty rather
than exact seed-specific values. Use simulation-based calibration across repeated
prior-predictive datasets; report rank histograms and coverage uncertainty.
Do not tune on final evaluation seeds. Include direct inference, plug-in GP,
uncertainty-aware GP, random, Sobol and posterior-targeted AL where applicable.
Report paired differences and uncertainty, not only averages. Record unsuccessful
runs and numerical failures. Claim benefit only when accuracy/cost tradeoff supports
it; no mandatory superiority threshold. Use existing benchmark artifact conventions
and CI validation. Phase 1 freezes the detailed protocol and records any deviations.
