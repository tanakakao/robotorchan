# Temporal extension: architecture and implementation contract

Baseline: 3b0ed048a6dcf5801f91586c034ed3e273c31ec9. This is a Phase 1 design record, not a claim of runtime compatibility. The 19-phase plan and additional cross-cutting requirements remain in force. The baseline evidence below is historical; see the current integration boundary at the end of this document.

## Architecture
Use existing models/standard, structured, robust, expressive, classification, acquisition/active_learning, optim/strategies, optim/trust_region, study and workflow. Introduce temporal/ for tensor time-axis, lag, splitting, forecast and update utilities, and models/temporal/ only for genuinely new model/inference implementations. Separate files by responsibility as implementations grow; no empty packages, duplicate optimizer or registry, speculative abstractions, monkey patches or new compatibility aliases. Keep low-level temporal data utilities independent of models, acquisition and workflow; model-specific forecast/update adapters may depend on model interfaces but models must not import those adapters. Workflow and study consume lower layers, never the reverse. Domain-specific alarms, RUL, controllers and materials workflows remain downstream. No new mandatory dependency without demonstrated need; CPU and optional-dependency-free imports must work.

## Evidence from baseline source
- models/standard/multitask.py: MultiTaskGP accepts covar_module; KroneckerMultiTaskGP accepts data_covar_module. Mixed variants construct their own covariance.
- models/structured/latent_kronecker.py: separate covar_module_X/T, posterior(X,T), fit; do not assume arbitrary asynchronous observations or generic acquisition compatibility.
- models/classification/{binary,multiclass,ordinal}/standard/single_task.py: custom covar_module and probability APIs; multiclass has explicit fit and latent posterior. Reuse these, distinguish latent and probability distributions; mixed variants construct kernels.
- models/robust/replicate_noise.py: replicate aggregation and empirical variance, not evidence of future heteroskedastic prediction.
- optim/contextual.py: ContextualOptimizer.optimize and extract_decisions.
- models/factory.py: constructor discovery and registry resolution.
- study/decoupled.py: decoupled proposer and budget handling.
- workflow/problem.py: ProblemSpec and task/observation/objective semantics.
These are static source findings, not executed tests.

## Contracts
Tensor-first; time dimension normalized to nonnegative index; consistent units and origin fitted only on training history. Preserve original timestamps where needed. Separate observation, availability, decision, evaluation start/end and target time; distinguish controllable duration. No future observations or fitted preprocessing in historical decisions. Handle missingness explicitly, do not silently interpolate across split boundaries. Preserve dtype/device, batch and q semantics. Use existing fit/posterior APIs and public BoTorch conditioning where supported; distinguish conditioning from hyperparameter refit. New posterior implementations must document mean, variance, joint sampling, base samples and differentiability support; no blanket acquisition compatibility. Forecasts distinguish latent versus observation noise and known versus unknown future covariates. Joint trajectory samples must preserve dependence. Additive GP components require cross-component posterior covariance; for independent priors and Gaussian observations cross covariance is -K_i(*,X) K_y^{-1} K_j(X,*). Use solves, not explicit inverse. Trend is not necessarily physical degradation.

## Implementation roadmap and gates
2: time conversion, irregular sampling, masks, lags, series-aware splits; leakage tests.
3: reuse native kernels and existing GP; only add missing mathematically valid kernels; fit/posterior/forecast/candidate tests.
4: additive component posterior, joint sampling and reconstruction; identifiable and confounded examples.
5: change point/window, nonstationarity, regime and generic change detection; PSD and online leakage tests.
6: NAR/NARX, distributed lag and delay; causal feature alignment.
7: linear state-space GP, filtering/smoothing, irregular discretization, exact Matérn cases and approximation labels; GPSSM separate nonlinear inference, no false Gaussian posterior guarantee.
8: multitask, LMC/ICM, spatiotemporal and Kronecker; asynchronous/missing outputs tested separately.
9: robust likelihood, heteroskedastic, replicate, uncertain input, censored and correlated noise; distinguish noise from latent variance.
10: sparse, SKI, Toeplitz, Kronecker, local and state-space scaling; benchmark accuracy and resource use.
11: refit, warm start, conditioning, windows, discounting, online variational and state-space update; validate objective and retained state.
12: direct, recursive and joint forecast, trajectory uncertainty, scenarios; compare mean plug-in versus distribution propagation.
13: binary, multiclass, ordinal, multitask, deep, high-dimensional and non-GP compatibility; test class probability normalization and temporal calibration.
14: fixed-time existing acquisition first; dynamic UCB/EI/TS, discount/window/restart, dynamic TR, forecast and lookahead; dynamic regret and time constraints.
15: temporal AL variance/entropy/BALD, integrated variance and information gain, forecast/change-oriented, cost and batch; distinguish archive queries from future measurements.
16: single/multiobjective, constrained, safe, robust, contextual, fidelity, cost, decoupled, transfer, causal, combinatorial, mixed, q and classification AL; safety guarantees conditional on drift assumptions.
17: existing factory, registry, capability, ProblemSpec, recommendation, study, DataFrame, storage/resume; preserve low-level single-candidate path.
18: rolling-origin baselines, proper scores, calibration, dynamic regret, cost, memory and runtime; equal budgets and multiple seeds.
19: Japanese theory/guide/notebooks, user-facing examples and final regression verification. Forecast-only notebooks need not propose candidates.

For each phase record existing verified / newly implemented / conditional / mathematically inappropriate / technically unsupported. Static candidate reuse is not verified support. Test direct dependencies and relevant cross-cutting combinations, not unrelated repository-wide audits. Add tests and docs with implementation; no audit-only completion for implementation phases. Keep PRs coherent by feature, avoid artificial micro-phases. No API or package skeleton added in Phase 1.

## Upstream API and literature decisions

The project metadata requires Python >=3.11 and botorch>=0.18.1,<0.19; pandas is already optional via dataframe. BoTorch 0.18 release notes require PyTorch >=2.4. Keep dependency metadata unchanged. Stable/latest documentation is evidence of public interfaces, not a substitute for tests against the supported version range.

- [BoTorch model API](https://botorch.readthedocs.io/en/stable/models.html): reuse SingleTaskGP, ModelListGP, MultiTaskGP and public condition_on_observations where supported. Conditioning returns a new model; validate robotorchan raw training data metadata and fixed-noise transforms before online reuse. MixedSingleTaskGP exposes cont_kernel_factory; verify actual behavior on supported versions rather than assuming all mixed wrappers accept custom kernels.
- [BoTorch releases](https://github.com/meta-pytorch/botorch/releases): OrthogonalAdditiveGP and LatentKroneckerGP already exist in the 0.18 series. Evaluate OrthogonalAdditiveGP for Phase 4 before creating a new model; its orthogonality assumptions are not interchangeable with arbitrary additive temporal decomposition.
- [GPyTorch kernel API](https://docs.gpytorch.ai/en/latest/kernels.html): use native PeriodicKernel, ScaleKernel and kernel products/sums, spectral mixture and grid interpolation. Preserve units of period_length and active_dims. Grid methods require suitable stationary kernels and structured inducing grids; irregular observations are not themselves a regular grid.

Primary design references checked at publisher abstract or paper level:
- [Wilson and Adams (2013)](https://proceedings.mlr.press/v28/wilson13.html), Gaussian Process Kernels for Pattern Discovery and Extrapolation: stationary spectral mixtures, Phase 3.
- [Hartikainen and Särkkä (2010)](https://doi.org/10.1109/MLSP.2010.5589113): temporal state-space GP, Phase 7. Half-integer Matérn admits finite exact representation; squared exponential requires approximation.
- [Särkkä and Hartikainen (2012)](https://proceedings.mlr.press/v22/sarkka12.html): spatiotemporal state-space inference with separability conditions, Phase 8.
- [Frigola et al. (2014)](https://proceedings.neurips.cc/paper_files/paper/2014/file/875b60cf697a9e09e12c0f07b982e431-Paper.pdf): nonlinear GPSSM with variational and sequential Monte Carlo inference, Phase 7; distinct from linear state-space GP.
- [Bui et al. (2017)](https://proceedings.neurips.cc/paper/2017/hash/f31b20466ae89669f9741e047487eb37-Abstract.html): streaming sparse posterior and hyperparameter updates, Phase 11.
- [Bogunovic et al. (2016)](https://proceedings.mlr.press/v51/bogunovic16.html): Markov time-varying GP-UCB, reset and gradual forgetting, Phase 14; regret claims require stated drift assumptions.

Use original implementations based on mathematical descriptions or existing installed public APIs, not copied third-party source. No new external code or datasets introduced; check license of any subsequently proposed code/data before adoption. Detailed derivations and exact-version runtime checks are acceptance gates of the respective implementation phases.

## Phase 1 disposition

Design baseline and upstream selection are established. No runtime support is claimed until implementation tests pass. Phase 2 can proceed after this contract PR passes CI and is merged. Phase 2 should deliver a coherent tensor-first time-axis, lag, missing-data and temporal split implementation with tests, rather than further planning-only PRs.

## Phase 2 usage

Observation-step lags and elapsed-time lags are distinct. Step lags use ordered rows
within one series; elapsed lags use the latest finite observation at or before the
requested lag time that was available at the decision time. A maximum age can
reject stale observations. Duplicate timestamps in step lags are rejected; elapsed
lookup chooses the first eligible row on a timestamp tie. Aggregate replicates
before lookup if that policy is not appropriate.

```python
import torch
from robotorchan.temporal import (
    TimeAxis,
    elapsed_lag_features,
    forecast_times,
    lagged_rows,
    rolling_origin_splits,
)

t = torch.tensor([0.0, 1.0, 3.0, 4.0, 7.0, 8.0, 10.0, 12.0, 15.0], dtype=torch.double)
y = torch.sin(t / 3).unsqueeze(-1)
X, Y, decision, target = lagged_rows(t, y, lags=[0, 1, 2])
for train, test in rolling_origin_splits(
    t[decision], t[target], origins=[8.0, 10.0], test_duration=2.0
):
    axis = TimeAxis.fit(t[decision[train]])
    train_time = axis.transform(t[decision[train]])
    test_time = axis.transform(t[decision[test]])

# Build inputs without any future labels.
origins = torch.tensor([15.0], dtype=t.dtype)
future_X, valid = elapsed_lag_features(t, y, origins, lags=[0.0, 3.0], max_age=2.0)
future_t = forecast_times(origins[valid], [1.0, 3.0])
```

For pandas input, use `dataframe_to_tensors(frame, time_column="time",
value_columns=["y"], origin=origin)` with timezone-aware datetimes and an
explicit origin, or omit origin for numeric coordinates. Numeric missing values
remain NaN. The optional dataframe dependency is not imported until conversion.
Row-based exogenous availability is independent of response availability; callers
must supply the latest actual availability across all included covariates or
ensure the covariates are already known. Future covariate scenarios and recursive
uncertainty propagation belong to Phase 12. Rolling splits enforce label
availability but do not validate preprocessing performed outside these utilities.

Elapsed lag features are target-free and do not automatically align arbitrary
future targets to observed rows. Use explicit target times and availability for
supervised labels and evaluation. The reference implementation uses per-decision
search; large-scale acceleration is deferred to Phase 10 as appropriate.

## Temporal kernel usage

Reuse native GPyTorch covariance modules with the existing SingleTaskGP.
The following example fits a model and predicts at a future time.

```python
import torch
from gpytorch.kernels import RBFKernel, ScaleKernel

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal import make_temporal_kernel

t = torch.tensor([0.0, 0.1, 0.3, 0.5, 0.8, 1.0], dtype=torch.double)
u = torch.linspace(0, 1, len(t), dtype=t.dtype)
X = torch.stack((t, u), dim=-1)
Y = (torch.sin(2 * torch.pi * t) + u).unsqueeze(-1)
time_kernel = make_temporal_kernel("locally_periodic", period_length=1.0)
control_kernel = ScaleKernel(RBFKernel(active_dims=(1,)))
model = SingleTaskGP(X, Y, covar_module=(time_kernel + control_kernel).double())
model.fit()
posterior = model.posterior(torch.tensor([[1.1, 0.5]], dtype=X.dtype))
```

## Additive conditional decomposition

The existing orthogonal additive model orthogonalizes feature-specific kernels
on a reference measure; it is not a generic decomposition of independent
latent processes acting on the same time coordinate. Reuse SingleTaskGP with
a native top-level AdditiveKernel instead. The decomposition helper reads
the fitted model's current training state and kernel children. Each child
represents one independent zero-mean prior process, including product children.
The deterministic mean is reported separately. For Gaussian conditioning,
cross-component covariance is negative in the algebraic sense of the subtracted
Gram product, but individual off-diagonal entries need not be negative.
Joint samples retain this dependence. Standardize rescales components and
cross-covariances, assigning the outcome offset only to the baseline.

Initial support is unbatched scalar exact Gaussian regression, with learned or
fixed observation noise and explicit input coordinates. Nonlinear outcome
transforms, input transforms, multi-output and variational decomposition are
not silently approximated. Dense factorization is a reference implementation.
No new model class or registry entry is required. Identifiability depends on
kernel structure and data, and is not guaranteed by conditioning.

## Time-varying regime covariance

Reuse the existing Gibbs covariance for continuously varying local lengthscale.
Change-point and temporary-window covariances use independent GP children
weighted at both endpoints: sum_i w_i(x) k_i(x,x') w_i(x'). This preserves PSD.
A shared kernel outside the gate allows cross-regime covariance. Smooth
change-point location and positive width can be fitted; hard boundaries and
window endpoints are fixed. The gates are deterministic weights, not posterior
regime probabilities. Multiple boundaries can be represented by composition.
The rolling mean-shift score compares two adjacent historical observation
windows and is descriptive, not calibrated detection or an alarm. It never
uses future rows and does not impute missing values. Irregular elapsed-duration
windows, probabilistic run-length inference and richer diagnostics require
separate validation. Domain-specific alert policies remain downstream.

MultiRegimeKernel implements fixed ordered boundaries using a common
transition width and adjacent differences of ordered sigmoid gates. All
weights are nonnegative and sum to one; the hard variant assigns a boundary
to the right interval. The covariance is a weighted sum of independent
children. Elapsed mean shift uses adjacent physical-duration windows and
explicit availability timestamps; missing values are excluded per channel.
These are not inferred latent-state probabilities or calibrated alarms.
Mixed q-batch smoke tests fix time and category for the complete batch;
unrestricted heterogeneous joint optimization remains a later integration gate.

## Autoregressive features and supervised rows

NAR/NARX is a representation of the input and target, not a replacement
for the native GP posterior. Separate response and exogenous lags use
observation-step offsets in each series. Zero denotes the decision row.
Target-free features include the latest valid decision; supervised rows
reuse that path and attach one or more positive-step targets, with horizon
major output columns and explicit row provenance. Response availability
cannot precede observation; exogenous availability may precede the row
when known in advance. Targets are not required to be available at the
decision, but all target availability must be checked at training cutoff.
No recursive mean substitution or trajectory uncertainty approximation
is introduced here. Elapsed-time alignment remains a distinct contract.

Elapsed NARX supports distinct response and exogenous timestamps in a single
series. Target matching is earliest observation at or after a nominal horizon
within an explicit tolerance (zero by default). The actual target row is
retained; no interpolation or backward target matching is used. Distributed
lag projection takes an explicit fixed basis and preserves channels.
Lag candidate comparison intersects decision rows and requires identical
targets, then uses common rolling-origin folds with latest target availability.
The caller's predictor must fit fresh models and all preprocessing within
each fold. Outer test data must be reserved for final evaluation.

## Linear state-space Matérn inference

Exact stationary half-integer Matérn (0.5, 1.5, 2.5) is represented by
continuous linear drift, stationary covariance and scalar observation
projection. Matrix exponential and stationary covariance identity provide
irregular-time discretization. Filtering uses Joseph covariance updates,
missing NaN observations skip the update, and RTS smoothing uses future
observations within the supplied sequence. The scalar observation noise
may vary by row. The log likelihood and state moments preserve autograd.
Initial state is stationary and centered. These functions are not BoTorch
models and do not implement a joint candidate posterior; native dense GP
remains the candidate model until a joint state-space posterior is validated.
Nonlinear GPSSM inference is a separate contract.

### BoTorch-facing state-space model

StateSpaceMaternGP in models/temporal uses the standard BoTorch Model
and native GPyTorchPosterior with a joint covariance. Adam fit optimizes
innovations likelihood and keeps the best finite iterate. No GPyTorch
MLL is advertised. Future-only queries use the terminal filtered state
and a rank-d state correction to the native Matérn covariance formula.
Past or mixed queries merge time rows and use RTS cross-covariances.
Repeated times are represented by zero-duration state transitions;
sampling of singular duplicate-point covariance follows upstream
numerical handling. Observation-noise tensors are in original units;
fixed training noise does not imply a future noise model.
The direct constructor and callable factory are available; named registry
and workflow capability integration are Phase 17 gates. The current model
is scalar, unbatched in training, single time dimension, and does not
advertise fantasies or conditioning. Filter histories are recomputed at
each posterior call; online state caching is a later gate.

### Conditional nonlinear transition inference

The GPStateSpaceModel accepts an existing fitted BoTorch GP with state
outputs and explicit known observation matrix, observation variance and
process variance. It performs marginal-GP transition sampling in a
bootstrap particle filter, not joint inference over a shared latent GP
function or latent transition training data. Correlated GP output
covariance is approximated diagonally. Controls are discrete-step inputs,
not continuous-time dynamics. Particle filtering preserves weights,
effective sample sizes, means and full empirical state covariances;
missing channels are omitted from the observation likelihood.
Exact linear Matérn discretization additionally uses a Van Loan block
exponential for small intervals to avoid stationary subtraction loss.

## Phase 8: multivariate and spatiotemporal observation contracts

TemporalTaskData converts wide partially observed outcome tables or
independent task schedules to native long-format MultiTaskGP rows.
Task labels are original zero-based channel positions; row provenance
is retained, and missing outcomes are not imputed. An entirely missing
task is not fabricated as training data. The caller must separately
validate identifiable task coverage. Space-time covariance uses native
GPyTorch products and sums over disjoint active dimensions. Product
covariance is separable, but arbitrary observation locations need not
form a Kronecker grid. Complete block designs can use KroneckerMultiTaskGP;
asynchronous observations use MultiTaskGP. LatentKroneckerGP, LMC and
spatiotemporal state-space inference remain subsequent Phase 8 work.

### LMC and incomplete Cartesian grids

make_lmc_kernel composes distinct native input kernels with independent
IndexKernel task covariances. This is a sum of separable components,
including each IndexKernel's diagonal residual. Use native SingleTaskGP
on explicit task rows, not MultiTaskGP (which would multiply by another
task covariance). Fixed task IDs are required for continuous candidate
optimization; mixed per-candidate tasks and simultaneous multiobjective
output semantics are not inferred from scalar long-format rows.
space_time_grid retains exact spatial/time coordinate provenance and
NaN holes; it rejects duplicate pairs and entirely unobserved axis
coordinates. Existing LatentKroneckerGP performs masked grid inference
and native pathwise sampling. It remains a structured grid posterior,
not an ordinary multiobjective output posterior.

### Multivariate state inference and LMC output view

Coregionalized finite state systems use independent scalar temporal
components and an explicit mixing matrix. A finite spatial covariance
factor with identical temporal components represents a separable spatial
field at a fixed set of locations. The multichannel filter handles
asynchronous missing channels and diagonal observation noise, and
returns the existing KalmanResult for RTS smoothing. Future joint
moments use interleaved time/output covariance. This is a finite-location
representation, not a spatial interpolation or infinite-dimensional
state-space solver. Hyperparameters and mixing can be differentiated;
a dedicated learned state-space BoTorch model is subsequent work.

LongFormatMultiOutputGP exposes a fitted scalar long-format model as a
native multitask Gaussian posterior, using explicit final-column task
IDs and the full joint covariance. Training stays with the underlying GP.
This model view is not a new independent GP or a replacement for
MultiTaskGP. Formal registry integration is deferred to Phase 17.

MultiOutputStateSpaceMaternGP adds native fit and joint Gaussian posterior
for finite latent Matérn mixtures with learned mixing or fixed spatial
factors, learned or fixed diagonal observation noise, and historical
queries through RTS cross-covariance. Unit latent variance avoids redundant
amplitude parameterization. All output channels need training observations.
No arbitrary-location interpolation, caching or fantasy update is implied.

Shared lengthscale mode uses one trainable scalar expanded across equal
Matern orders; with fixed mixing this preserves the prescribed spatial
covariance times a shared temporal covariance throughout fitting.
Mixed space-time LMC composes native categorical kernels with disjoint
time/spatial dimensions; the long-format model view inserts task IDs
rather than optimizing them. Mixed q>1 uses native sequential mixed
optimization, not exhaustive joint categorical assignment. Fixed time
remains fixed during candidate selection. Time-only finite-state models
do not accept arbitrary mixed design coordinates.

## Phase 9: temporal observation noise and robust inference

Reuse existing Student-t, contaminated Gaussian, robust relevance pursuit,
heteroskedastic, replicate and uncertain-input GP models before adding
specialized temporal inference. A temporal feature is not automatically
an aging trend, and a short-scale signal is not automatically noise.
Known white noise, colored measurement errors and latent environmental
effects have distinct semantics. The multichannel filter accepts an
additional PSD contemporaneous noise covariance and selects observed
submatrices. Independent colored error states are augmented separately
from signal states, with distinct observation projections and posterior
cross-covariance. This is exact linear Gaussian inference at fixed
parameters, not automatic signal/noise identifiability. Trainable
colored-noise models, robust state inference, censoring, replicate
extensions, uncertain-time prediction and documentation remain Phase 9
work. Time validation and temporal split contracts remain unchanged.

The scalar ColoredNoiseStateSpaceGP reuses the existing state-space fit
and separates signal, colored error and white noise in its posterior.
Calibration error parameters are fixed by default; optional learning is
not evidence of identifiability. The joint component posterior retains
cross-time and signal/error cross-covariance. The smoother supports an
alternative output projection without changing the observation model.
Existing robust scalar and long-format variational GPs accept native
custom kernels; mixed scalar variants accept continuous kernel factories.
Joint heteroskedastic response and log-noise kernels are independently
configurable. Default constructors and likelihoods remain unchanged.

MultiOutputStateSpaceMaternGP accepts a fixed or learned low-rank white
channel-noise factor, added to its independent diagonal noise. Historical
and future latent conditioning use the same covariance; noisy predictions
add the full channel block per independent query measurement.
Robust innovation reweighting is an explicitly approximate causal
Gaussian filter with common observed-channel weight, not an exact
Student-t posterior or likelihood. It reuses the multichannel Joseph
update and exposes its weights. Replicate aggregation groups exact full
design rows only, retains per-channel counts and provenance, distinguishes
individual and mean variance, and requires calibrated singleton noise.
Missing replicate channels retain NaN and must be masked before exact GP
training. No pooling across nearby times or future observations is implied.

Replicate log-variance observations use Gaussian chi-square bias and
trigamma sampling variance; fixed-noise GP fitting stays with native
SingleTaskGP, with an explicit lognormal predictive mean. Zero sample
variance and singleton groups are not treated as measured log variance.
Scenario moment matching integrates scalar joint Gaussian posteriors
over complete candidate-batch scenarios, preserving between-scenario
covariance and permitting common time shifts. It does not assert a
Gaussian mixture is Gaussian, infer multitask layout, or learn latent
training times. CensoredSingleTaskGP uses exact-density and interval-mass
terms in a quadrature ELBO; finite bound proxies are initialization only.
Known noise scale is fixed, latent predictions are not clipped, and
censored observation prediction is not represented as Gaussian.

MultiOutputColoredNoiseStateSpaceGP independently parameterizes signal
and colored-error coregionalization, reusing the multichannel filter,
RTS projection and native joint Gaussian posterior. Observation prediction
adds colored cross-covariance and independent per-measurement white
channel covariance. Censored scalar variational GP accepts native mixed
covariance or a full long-format LMC kernel; LongFormatMultiOutputGP
preserves output covariance without duplicated training. Scenario
integration requires explicit multi-output covariance layout and
ScenarioMomentGP exposes a Gaussian moment approximation for acquisition
optimization, not exact mixture utility. Candidate-specific scenarios
require matching q; category offsets and feasible actual-time ranges
are caller responsibilities.

## Phase 10: scalable temporal GP

Model constructors live in models/temporal/scalable.py and reuse native exact
and variational GP wrappers. Time-only SKI uses a stationary grid kernel and
locally disables LOVE prediction approximations for variable t-batch sizes.
SVGP selects chronological observed inducing rows; mixed inducing rows are
fixed. Independent multioutput SVGP returns native ModelList. Local GP fixes
its subset before fitting and respects an optional observation-time cutoff.
StateSpaceMaternGP supports terminal-only filtering and explicit frozen
future-inference snapshots; validation still scans parameter/buffer snapshots.
Training and historical smoothing retain their existing contracts.
Benchmark diagnostics live in temporal/scalable_benchmark.py; the notebook
uses those functions rather than duplicating evaluation code. RSS is a
whole-process peak, and matrix-factor storage is a separate theoretical metric.
No online updating or arbitrary nonstationary SKI support is implied.

## Current integration boundary (Phases 17–19)

The public workflow uses the existing models/acquisition/optim factories and workflow capability layer. Builder metadata describes argument-dependent construction; it is not a second model-capability registry. Class inventories and builder inventories remain separate. Model-driven candidate proposals retain their native state and return types rather than being coerced into scalar acquisition optimizer results.

The existing Study supports timed scalar trials and supported timed decoupled proposals; this does not create a separate temporal Study or imply support for all specialist optimizers. Forecast workflows delegate to the existing temporal prediction and backtest functions. Domain-specific controllers, production job execution, concurrent durable reservations, and RUL workflows remain outside this contract.

Current user contracts: [Capability-aware workflow](../../docs/capability_workflow.md), [model selection](../../docs/getting_started/model_selection.md), [forecast guide](../../docs/guide/temporal_forecasting.md), [Dynamic BO guide](../../docs/guide/dynamic_bo.md), and [Temporal AL guide](../../docs/guide/temporal_active_learning.md). Evaluation evidence and its limits are documented in the [frozen benchmark campaign](../../benchmarks/temporal/results/2026-12-08/README.md); successful execution is distinct from structural compatibility and quantitative superiority. Original campaign archive registration is still an outstanding storage task.
