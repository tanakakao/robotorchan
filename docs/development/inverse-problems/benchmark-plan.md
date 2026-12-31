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

## Phase 1 protocol freeze

- CPU float64 smoke uses the two fixed designs in [the prototype](implementation-status.md#deterministic-smoke-evidence).
  No stochastic replication or budget sweep applies to deterministic conditioning.
  Count forward evaluations separately from analytic matrix operations.
- For research use paired seeds 1000–1019, independent reference streams
  2000–2019 and development seeds 0–9. Share ten initial Sobol points across
  surrogate policies. Score cumulative budgets 10, 25, 50 and 100, including
  initialization, failures and repeated calls. Count each batch member. Log
  likelihood calls separately from simulator calls. Use equal cumulative declared
  cost for multi-fidelity and report any unused budget.
- Record Euclidean mean and Frobenius covariance errors. Use 2048 draws per
  distribution for unbiased squared MMD (Gaussian kernel, exclude within-sample
  diagonals, bandwidth fixed to median nonzero pair distance on independent
  reference draws). Retain negative estimates. Report held-out log predictive
  density, mode masses where applicable and 90% equal-tail marginal coverage.
  For quadrature double grid resolution and extend bounds until changes in
  moments fall below 1e-6 relative plus 1e-8 absolute, otherwise flag unresolved.
- Use 200 prior-predictive datasets (seeds 3000–3199), 99 independent posterior
  draws per rank where feasible, ten equal rank bins and Wilson 95% coverage
  intervals. Report dependence or inadequate ESS. Estimate MC error from
  independent replicate estimates. Report paired mean differences with 95%
  paired bootstrap intervals (10000 resamples, seed 4000), paired completion
  counts and all failures separately.
- Record wall seconds for simulation, fitting, acquisition and inference, peak
  process RSS, hardware, versions, settings and diagnostics. Use existing benchmark
  report provenance and CI validation. Record deviations before evaluation.

## Phase 9 numerical comparison

Before evaluation, fix the design in
[the executable comparison](../../../benchmarks/active_learning/inverse_design.py).
Use the paired seeds and budgets above with a common scrambled Sobol pool
of 256, the first ten shared, then one query without replacement. Compare
uniform random pool selection, Sobol order, maximum variance, local
posterior times variance, posterior-weighted forward IVR and log-likelihood
GP density IVR. Use the integrated forward likelihood for the first five.
Report absolute errors in physical posterior mean, variance and left-mode
mass against a direct grid, paired bootstrap differences and acquisition
overhead. This is a fixed-data numerical test on a compact interval. Exact
grid sums replace sampling diagnostics and independent reference draws.
Defer MMD, predictive scores, replicated coverage, SBC and persistent
research reports to broader validation. Do not tune on evaluation seeds.

## Phase 10 numerical comparison

Use the standard normal location prior, two conditionally independent
unit-variance normal readings and fixed data (0, 2). Compare rejection
ABC using the mean at tolerances 0.05, 0.25 and 1, and the first reading
at 0.05. Pair 131072 proposals per seed 1000–1019 across settings.
The larger budget replaces small design prefixes because rejection
at narrow tolerances leaves few usable draws. Compare moments with the
exact event-conditioned distribution and the direct posterior. Measure
the two-reading Gaussian synthetic log density error at theta = 0.5
with 10, 25, 50 and 100 replicates per seed. This is a density estimate,
so it has no posterior coverage or MMD by itself.

For ABC rank checks generate a prior draw and two readings for seeds
3000–3199. Add a common independent Uniform(-0.25, 0.25) shift so the
observed mean follows the tolerance-smoothed model. Use the first 99
accepted draws out of 131072 proposals per dataset, inference seed
equal to data seed plus 10000. Record shortfalls, ten rank bins and
central 90% rank coverage. Analytic references replace reference draws.
These checks isolate tolerance, summary and simulation errors. Defer
broader predictive and distribution-distance benchmarks to Phase 19.

## Phase 11 numerical comparison

Use the Phase 10 Gaussian location example and the full observation
(0, 2). For each seed 1000–1019 share 1024 prior-predictive training
pairs across the three sbi trainers, including their validation split.
This fixed budget gives enough rows for minibatches and held-out
validation. It replaces the small design prefixes. Cap each fit at 50
epochs and keep all fits, including those reaching the cap. Record
training status and marginal range flags. Compare absolute errors in
posterior mean and variance against the exact normal posterior using
the existing paired bootstrap protocol. Score native posterior potentials
on [-8, 8] at 4097 points and compare with 16385 points on [-16, 16].
Flag unresolved moment differences at the Phase 1 threshold. Use float32
for the sbi contract and float64 for normalization and references.

Check the first seed's amortized posterior for each method on the same
200 fresh prior-predictive datasets (3000–3199, no ABC smoothing).
Use 99 independent categorical draws per rank on the fine grid and
report central coverage and rank counts. This checks inference conditional
on one training set and finite grid. It does not test MCMC mixing.
Defer held-out predictive scoring and MMD to the broader benchmark suite.

## Phase 12 numerical comparison

Freeze two CPU float64 checks before evaluation. First use a scalar standard
normal location on four retained sensors, common error variance 0.25 and
independent variance 0.04. Compare the joint Gaussian and its pointwise
diagonal using the same 200 prior-predictive datasets, ranks, coverage and
paired bootstrap protocol above. Use exact Gaussian moments as the reference
and recover the implemented moments from log density differences at -1, 0, 1.
No training budget applies.

Then condition one coordinate GP with fixed initial hyperparameters on
ten deterministic curves of theta times (1 + t squared) over [0, 1].
Observe the curve at theta 0.43 on an irregular grid with missing nodes,
measurement SD 0.05 and uniform parameter prior on [0, 1]. Compare direct,
plug-in, joint and diagonal latent covariance at 2049 and 4097 trapezoid
nodes. Check the joint likelihood against dense scalar GP rows and an
explicit sensor matrix. For the integral measurement check discretization
on 17, 33 and 65 squared-coordinate nodes against the analytic integral.
This deterministic comparison has no random designs, acquisition, tuning
or stochastic reference. Defer predictive scores, MMD, budget sweeps and
persistent research reports to the broader benchmark phase.

## Phase 13 numerical comparison

Freeze a deterministic CPU float64 spring calibration on five signed
displacements x = (-1, -0.5, 0, 0.5, 1) mm. Use forces y = 1.2 x N
and independent measurement SD 0.1 N. Restrict stiffness to (0, 2)
N/mm with normal prior SD 0.5 and centers 0.5 and 1.5. Compare zero
discrepancy, a random slope with SD 0.5 N/mm and a random offset with
the same covariance trace. The offset direction is orthogonal to x.
Check physical posterior moments against the truncated normal law using
513 raw nodes on [-20, 20] and 1025 on [-25, 25]. Require changes and
reference errors below 1e-6 relative plus 1e-8 absolute. Report sensitivity
to prior center and the covariance-whitened mean Jacobian in physical
units. This isolates structural confounding with fixed data and known
covariances. Use exact conditioning and quadrature without stochastic
replication, acquisition, surrogate training, MMD or predictive scoring.

## Phase 14 numerical comparison

Freeze a CPU float64 scalar trajectory with constant unknown level
theta (standard normal prior), latent Brownian motion starting at mean
0.2 and variance 0.36, diffusion intensity 0.12 and independent reading
variance 0.04. Use times (0, 0.07, 0.25, 0.6, 1.1, 1.4, 2) and omit
the third reading. Compare the innovation likelihood with the analytic
dense covariance at theta = -1, 0, 1. Check the smoothed initial state
against Gaussian conditioning at zero. Recover Gaussian posterior moments
from the three log target values. Compare the correct joint law with
fixing the initial state at its mean and with a diagonal approximation
preserving each marginal variance. Use the 200 paired prior-predictive
datasets, ranks, Wilson and bootstrap intervals from the Phase 1 protocol.
Use the known Gaussian law for independent posterior draws. No training,
acquisition or stochastic reference is needed. Defer MMD, predictive
scores and broad cost comparisons to the benchmark phase.

## Phase 15 numerical comparison

Use the existing multifidelity_oscillatory problem, target fidelity 1,
lower fidelity 2/3 and its evaluate_cost (1 and 0.5). Observe 0.06 with
Gaussian SD 0.02 and a uniform prior on [0, 1]. Compare high-only Sobol,
mixed Sobol (two low then one high, repeated), random affordable pairs,
high-only posterior-weighted IVR and mixed IVR per cost. Share a scrambled
256-point Sobol design and ten initial high calls. Count each new
(parameter, fidelity) pair once, without replacement. Use the Phase 1
seeds and cumulative budgets, including initialization. Stop at each
budget before continuing. No look-ahead to future responses.

Keep the same SingleTaskMultiFidelityGP with initial hyperparameters,
default standardization and fixed simulation variance 1e-5 in all arms.
Compare integrated and plug-in physical posterior mean, variance and
mass below 0.5 to direct high-fidelity quadrature at 2049 and 4097
nodes. Use 65 midpoint references for IVR, one new simulation per
decision. Report paired bootstrap differences, cost, calls and overhead.
This fixed-data comparison uses deterministic quadrature. Defer MMD,
predictive scores and repeated-data calibration to wider validation.

The seed 0 preflight stopped before fitting because the direct mass
below 0.5 changed by 2.62e-7 between 2049 and 4097 trapezoid nodes,
exceeding tolerance. Double resolution again to 4097 and 8193 for
both direct and surrogate checks before running the paired seeds.
For surrogate estimates still outside tolerance, continue doubling
up to 32769 nodes and fail explicitly if unresolved.

## Phase 16 identifiability checks

Use CPU float64. Compare a 256-node field measured along two orthonormal
directions to its Gaussian conditioning solution. Change the standard
Gaussian prior center by two units along an orthogonal direction. Check
full MAP sensitivity and the reduced MAP and Laplace covariance on the
observed subspace. Report the variance lost by fixing the complement.
Count forward rows separately from conditioning and derivative algebra.
No seed or acquisition budget applies to these deterministic calculations.

For y = 1 with forward z², standard normal prior and noise standard
deviation 0.1, check both MAP branches and local ranks. Integrate on
4097 nodes over [-3, 3] and 8193 over [-5, 5] with trapezoid weights,
splitting the origin equally. Check both moments and positive mass.
Stress-test mixing with four random walks starting at -1, -1, 1, 1,
proposal SD 0.1, 128 warmup and 512 retained steps per chain, seeds
1000–1019. Report per-chain mode coverage, acceptance, split rank
diagnostics and replicate errors even if pooled mass matches by design.
These are fixed-data diagnostics of a failure mode. No sampler ranking,
repeated-data coverage, MMD or predictive performance claims.

In the development run the default L-BFGS estimates missed the elementwise
tolerance in both dimensions. Keep the original errors and pass flags.
For this quadratic case also check a single Newton correction using the
design update for full curvature and the constant Laplace covariance for
reduced curvature. Keep the original thresholds and data. This checks
the score and curvature algebra separately from optimizer termination.

## Phase 17 sequential design protocol

Use CPU float64 linear regression with a standard Gaussian intercept
and slope. Observe y = a + bx + e with independent noise SD 0.5.
Choose x from 21 equally spaced locations on [-1, 1], with replacement.
Charge 2 for |x| > 0.75 and 1 elsewhere. Start from the same two
unit-cost observations at ±0.5. No emulator or training set is involved.
Compare uniform random feasible selection, greedy parameter EIG and
greedy EIG per cost. Use cumulative cost checkpoints 10, 25, 50 and 100,
respect each checkpoint before continuing and count all measurements.
Share truth, noise by measurement index and an independent noisy test
reading at x = 0.9 across policies for each seed. Random choices use a
separate stream. Use development seed 0 then paired seeds 1000–1019.

Check each checkpoint against one joint Gaussian conditioning calculation
in parameter precision coordinates. Compare mean, covariance and summed
conditional EIG against exact joint entropy reduction using Phase 1
tolerances. Record costs, calls, acquisition, simulation and update times,
parameter error, marginal 90% coverage and held-out log predictive density.
Report paired bootstrap intervals for rate minus each baseline. This is
a design comparison with analytic references. Use exact posterior moments
instead of MMD or reference samples. Treat coverage as descriptive only.
Separately check calibration at cost 10 for the rate policy using seeds
3000–3199 and the Phase 1 ranks and Wilson interval for the slope.

## Phase 18 configuration parity

This phase adds dispatch and metadata only. Check a self-contained scalar
Gaussian fit against the exact MAP 0.8 (unit normal prior, unit response,
noise variance 0.25), including JSON save/load. Compare a configured
latent GP and its integrated likelihood with native BoTorch moments.
Use CPU float64, development seed 0, and paired seeds 1000–1019 to
compare SMC replay with direct native calls (128 particles, default
tempering). Require identical weights, particles, stage diagnostics,
evaluation counts and RNG isolation. Report maximum discrepancies and
failures. No new inference or design policy is being compared, so avoid
a budget sweep or a new calibration claim. Exercise optional packages
as dispatch smoke checks only, including absent dependency errors.

## Phase 19 visualization and likelihood-free artifacts

Extend Phase 10 to two independent standard normal coefficients with
readings at x = -0.5 and 1. The simulator returns intercept + slope x
plus independent standard normal errors. Condition on (0, 2). Use
GaussianInverseState for the direct reference and check it independently
in precision coordinates. Compare full-vector rejection ABC with radii
0.4 and 1.2 and mean-summary ABC at 0.4. Use 524288 shared proposals
per method and seed to allow 2048 accepted draws for joint comparisons.
Retain shortfalls as failures. No emulator or acquisition is involved.

Use CPU float64, smoke seeds 0–2 and research seeds 1000–1019. Use the
first 2048 accepted pairs per method for mean and unbiased covariance
errors, Phase 1 unbiased squared MMD and joint predictive log density
on fixed held-out readings (0.25, 0.75) at x = -0.25 and 0.75.
Draw independent Gaussian reference samples with seeds 2000–2019
and independent bandwidth samples with seeds 5000–5019. Use the median
nonzero pairwise Euclidean distance as the Gaussian kernel SD. Compare
each alternative minus narrow full-vector ABC with the Phase 1 bootstrap.
Retain signed MMD estimates. These fixed observations assess approximation
error, not parameter coverage.

Separately check 90% slope rank coverage on 200 datasets from the original
unsmoothed model, seeds 3000–3199. For full ABC radius 0.4 take the first
99 accepts in 65536 proposals with seed offset 10000. Report incomplete
datasets separately, ten bins and a Wilson interval on completed cases.
CI uses three datasets only. Illustrations use the first seed and a
separate 512-particle SMC run for the ESS panel. Neither plotting nor
SMC contributes to ABC scores. Persist raw JSON Lines, summary,
provenance and a figure using the existing benchmark pilot conventions.
