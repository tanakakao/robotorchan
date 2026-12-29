# Numerical contracts

## Probability and shape

Define posterior proportional to prior times likelihood. Distinguish normalized density
from unnormalized log target. MAP depends on parameterization; document the coordinate
system and include transform Jacobians for sampling in unconstrained coordinates.
Use log-space calculations, stable logsumexp and Cholesky solves rather than explicit
matrix inverse. Explicitly validate finite values, event dimensions, batch dimensions,
device and dtype. Use float64 for reference experiments. Do not silently clamp invalid
parameters or replace failed simulator values with valid observations.

## Observation and surrogate uncertainty

For Gaussian observation noise R and Gaussian emulator prediction with mean m and
covariance K, the marginal likelihood is Normal(y; m, R + K) when independent and
conditional assumptions hold. Include discrepancy covariance only with justified
independence or explicit cross-covariances. Do not add noise twice. Preserve covariance
across output coordinates and observation locations; diagonal approximation must be
explicit. Distinguish latent and noisy posterior. Hyperparameter plug-in is not full
Bayesian marginalization. For non-Gaussian likelihoods use justified quadrature or
Monte Carlo and report approximation error. A stochastic log likelihood is not
automatically valid for ordinary MCMC; pseudo-marginal methods require an appropriate
nonnegative unbiased likelihood estimator and correct state handling.

## Inference and diagnostics

Record chains, warmup, acceptance, divergences where applicable, rank-normalized
split R-hat and bulk/tail ESS where supported. Do not report unavailable diagnostics
as zero. Target R-hat <= 1.01 and adequate ESS (initial target 400 total for key
quantities), not a guarantee of convergence. Test multimodal and nonidentifiable
problems; report failure to mix. SMC must track normalized weights, ESS, temperature
schedule and resampling; evidence estimates require a validated estimator. VI must
report objective and approximation limitations. ABC tolerance and summaries define
an approximate target. Neural SBI must distinguish posterior, likelihood and ratio
estimators, training distribution and out-of-distribution observations.

## Active learning and sequential updates

Acquisition must identify the posterior error or information criterion it approximates.
Compare equal simulator budgets and separate acquisition overhead. Do not treat a
surrogate posterior as exact without validation. Preserve joint functional covariance,
mask missing observations consistently and account for discretization/quadrature.
Sequential updates must not reuse the same likelihood twice. Multi-fidelity inference
targets the declared high-fidelity model. Separate design variables from unknown
parameters. Report model discrepancy/parameter confounding and prior sensitivity.

## Failure and reproducibility

Return explicit status and diagnostic metadata; fail clearly for invalid covariance,
unsupported shapes or absent optional dependencies. Record seeds, versions, solver
settings, simulator calls and data provenance. Jitter is numerical stabilization,
not physical observation noise; report material stabilization. Never infer scientific
validity from CI success alone.
