# Functional GP, BO and AL — ADR 01 and evidence index

Baseline 10cd0a796b4585e8de81405e16e70f77b3d5be48 (main).
pyproject requires BoTorch >=0.18.1,<0.19 and torch >=2.4,<2.16.
Record resolved GPyTorch and linear_operator versions with each benchmark.
No new dependencies, model class or registry keys in this experiment.

## Decision and reproduction

Run `python examples/functional_curve.py` after editable installation.
Run `python -m pytest tests/examples/test_functional_curve.py tests/reduction/test_output.py tests/models/contracts/test_reduced_fit.py`.
See also `examples/notebooks/18_reduced_gp.ipynb`.

Fit OutputPCAGP(train_X, train_Y, n_components=2) on nine complete curves.
The synthetic response x sin(πt) + x² cos(2πt) belongs to a two-mode space.
This isolates regression error from truncation. Rank two is not justified for
moving peaks. The target comes from x=0.35 and never enters fit.
For each joint latent draw z decode y = μ + Bz, then maximize
U = −Σ_j w_j (y_j − target_j)². The check uses the independent identity
E[U] = −∫[(E[y]−target)² + Var(y)]dt with trapezoid quadrature.
A score near zero is better. A mean-only score misses uncertainty.
Ranking two fixed designs is a prediction demo, not an acquisition loop.

LinearOutputPosterior computes marginal variances assuming independent latent
outputs. In general the covariance is B Σ Bᵀ, including cross terms for
correlated coefficients. Preserve joint draws over q and coordinates for
band events. Report discarded-mode error separately. Latent variance excludes
future measurement noise. Pointwise intervals do not guarantee simultaneous coverage.

## Audit and gaps

Paths below are under tests unless marked src. Test references identify
existing evidence to rerun, not certification of functional combinations.

| Area | Classification | Public entry and evidence | Missing work or risk |
|---|---|---|---|
| Scalar and vector | existing | SingleTaskGP(train_X, train_Y), models/standard/test_single_task_gp.py, test_kronecker_multi_task_gp.py in same directory | Independent outputs lose cross-channel covariance |
| Function input | reusable-with-adapter | PCAInputReducer, reduction/test_input.py, LatentSpaceStrategy, optim/latent/test_latent_space_strategy.py | Decode candidates before checking physical limits |
| Curve output | existing | OutputPCAReducer(n_components, center=True), restore_posterior, OutputPCAGP, reduction/test_output.py, models/contracts/test_reduced_fit.py | Ordinary SVD ignores uneven node weights |
| Structured output | reusable-with-adapter | HigherOrderGP(train_X, train_Y), models/structured/test_higher_order_gp.py | Use tensor grids only after shape and sampling checks. No implicit singleton axis for 1D |
| Partial output | extension-needed | LatentKroneckerGP.posterior(X, T=None), models/structured/test_latent_kronecker_gp.py | Verify mask layout, shared coordinates and noise before accepting ragged data |
| Function to function | new | Compose train-only input reduction and output restoration, models/high_dimensional/reduced/test_reduced_gp.py | Separate grids, test unseen trajectories, quantify errors on both sides |
| BO | reusable-with-adapter | BoTorchObjectiveBridge, acquisition/test_composition.py, optimize_acqf | MC scalar objective returns sample × batch × q. Test gradients and constraints after decoding |
| AL | extension-needed | qPosteriorVariance, acquisition/test_active_learning_ensemble_contracts.py | A local score cannot measure global reduction after a partial observation |
| Physics and time | reusable-with-adapter | trapezoid_weights(nodes), physics/test_physics_integral_balance.py, optim/test_temporal_forecast_composition.py | Separate physical time from experiment index. Never condition on future data |
| Stage 0 | extension-needed | src/robotorchan/configuration.py contains OutputPCAGP, OutputPCAReducer, HigherOrderGP and LatentKroneckerGP options. See src/robotorchan/models/registry.py | Verify discovery and reconstruction independently of option presence |
| Deep GP and causal interventions | out-of-scope | Existing model families unchanged | Different intervention semantics |

## Contracts and placement

Reserve robotorchan.functional for shared grid validation, basis geometry and
metrics. Direct tensor APIs remain usable without configuration. Put fitted
transforms in reduction, GP kernels in models, sample utilities in objectives,
observation selection in acquisition/active_learning and decoding in optim.
Use visualization for curves and workflow for experiment history.

* Data use grid [m], values and boolean observed mask [n,m,c]. The example
  squeezes only c=1 at the model boundary. Keep channel units, coordinate units,
  observation variance and provenance. Require finite strictly increasing nodes,
  at least two for integration and finite observed entries. Reject duplicates,
  unsupported ragged inputs and extrapolation by default. Never learn zero fills.
  Store individual grids explicitly. Split specimens before interpolation or PCA.
* With basis Φ and physical weights W, G = ΦᵀWΦ gives squared distance
  ΔaᵀGΔa. Use the Jacobian when rescaling coordinates. Weighted FPCA applies
  SVD after multiplying centered data by W^(1/2), then unweights the modes.
  For H1 add the derivative Gram with a declared length scale.
* Designs [n,d] or input coefficients [n,r_in] map to [n,r_out].
  Predict at [...,q,d], decode samples [S,...,q,m,c]. Preserve dtype/device.
  A coordinate GP takes (x,t) rows and predicts all requested nodes jointly.
  It handles irregular sampling at the cost of a larger training matrix.
* For AL compare local ∫Var(y(x,t))dt with the expected drop in integrated
  variance over a fixed reference distribution of x and t after noisy
  observations A, divided by positive cost(A). Condition on just A. For fixed
  Gaussian parameters use the Schur complement K_RA(K_AA+Σnoise)^−1 K_AR
  via solves. Test full vs partial observations and redundant q candidates.
* Store versioned descriptors with canonical ID, grid reference and hash,
  axes, units, mask, noise, split IDs, representation, rank, bounds, solver,
  seed and package versions. Save training tensors, learned means, basis,
  transform parameters and model state separately from JSON. Validate shapes,
  schema and hashes before rebuilding and compare posterior and fixed-base
  draws after reload. Studio can read curve summaries and artifact references.
  No server dependency or arbitrary callable deserialization.

## Research choices

* [Shi et al.](https://pubmed.ncbi.nlm.nih.gov/17825005/) motivate a mean
  plus GP residual for batch curves. Hold out entire batches, not isolated nodes.
  [FDA review](https://doi.org/10.1002/bimj.202300363) and
  [scikit-fda](https://fda.readthedocs.io/en/stable/modules/representation.html)
  motivate distinct grid and basis representations. Compare reconstruction
  before regression, with optional interoperability only.
* [funGp](https://www.jstatsoft.org/article/view/v109i05) combines scalar
  and functional predictors. Compare reduced distances with raw vectors and
  product kernels on identical splits. A functional predictor need not be a decision.
* [Astudillo and Frazier](https://proceedings.mlr.press/v97/astudillo19a.html)
  model the expensive vector and apply a cheap utility. Future composite EI
  averages positive improvement per draw, unlike ranking by expected utility.
  Compare against a GP trained directly on loss.
* [Maddox et al.](https://proceedings.neurips.cc/paper/2021/hash/a0d3973ad100ad83a64c304bb58677dd-Abstract.html)
  exploit structured posterior sampling. Compare memory and sampling error on
  tensor outputs before replacing the low-rank route. The
  [HOGP example](https://botorch.org/docs/v0.15.1/tutorials/composite_bo_with_hogp)
  is historical guidance. Check [0.18.1 acquisitions](https://botorch.readthedocs.io/en/v0.18.1/acquisition.html)
  for scalarization requirements. Integrated variance of a scalar projection
  includes cross terms and generally differs from a weighted trace.
* [Gultchin et al.](https://proceedings.mlr.press/v216/gultchin23a.html)
  optimize intervention policies under causal assumptions absent here.
  No paper performance or full benchmark replication is claimed.

## Acceptance ledger

One gate per phase, closed only after its implementation, numerical evidence
and documentation pass review. Phases 01 through 17 merged. Phase 18 evidence follows below. Track 15 core
contract groups (02–16), each requiring all checks in its row. No group is
certified by this example. Track canonical configurable exports separately
(see Phase 16 for the model and acquisition inventory, aliases excluded).

| Phase | Required evidence |
|---|---|
| 01 | Audit, ADR, executable curve fit and numerical tests |
| 02 | Grid, units, masks, irregular round-trip and rejection tests |
| 03 | Linear, spline, Fourier and weighted PCA bases, Gram and fit state |
| 04 | L2/H1 and mixed kernels, PSD, gradient and grid convergence |
| 05 | Functional predictors and scalar covariates on unseen curves |
| 06 | Basis and coordinate outputs, structured eligibility checks |
| 07 | Independent input and output grids with held-out profiles |
| 08 | Joint sampling, variance, calibration and noise separation |
| 09 | Integrated target, peak and band utilities with gradients |
| 10 | Composite and profile BO proposals and closed loops |
| 11 | Local and global AL, whole and partial observations |
| 12 | Feasibility, risk and Pareto comparisons |
| 13 | Physical residuals, chronological splits and UQ |
| 14 | Fidelity, observation masks and cost accounting |
| 15 | Approximate versus exact scaling and accuracy |
| 16 | Discovery, configuration, Study, workflow and reload parity |
| 17 | Plots and nine benchmark families below |
| 18 | Theory, implementation guide, executed notebooks and audit |

Compatibility denominator starts at six explicit routes. Test PCA prediction
(q=2, no fantasy), PCA + qLogEI (continuous q=1), coordinate + qLogNEI
(q=2, noisy), profile + constrained optimize_acqf (q=1), multi-output +
qLogNEHVI (q=2, output constraints), coordinate + partial IVR (q=2, conditioning).
The initial prototype targets the first route. See Phase 18 for all six.
Notebook slots F01–F10 cover data, inputs, outputs, paired functions, target BO,
profile BO, AL, constrained physics/UQ, fidelity/scaling and workflow respectively.
The corresponding public numbers are 104–113.

PR smoke: seed 17, float64 CPU, 33 nodes, 256 draws, held-out RMSE <0.03,
expected utility atol 0.001 and rtol 0.03. Performance suite (9/9 exercised, see Phase 17):
seeds 0–9, same 12 initial designs, 64 held-out designs, grids 33/65/129,
20 additional full-curve cost units per method, partial cost observed fraction
plus 0.05 setup, capped at 1. Report paired mean, median, SD, failures,
runtime and peak memory. No speed or superiority threshold.

| Family | Comparator and primary metric |
|---|---|
| Analytic inputs | Flattened GP vs basis vs kernel, RMSE and grid drift |
| Peak inversion | Scalar GP vs independent vs composite, best integrated loss |
| Firing profile | Sobol vs constrained BO, feasible best response |
| Linear thermal lag | Linear vs coefficient vs coordinate, held-out integrated RMSE |
| Vibration | Physics vs residual GP, peak error and coverage |
| AL | Random vs local vs global, integrated MSE per cost |
| Multiple objectives | Scalarization vs constrained Pareto, feasible hypervolume |
| Fidelity | Fine only vs interpolation vs joint, fine regret per cost |
| Scaling | Exact vs latent vs variational, n=32/128/512, c=1/3, ranks 2/8, q=1/4 |

For analytic quadrature require constant/linear errors below 1e−10 in double
on [0,1]. For smooth nonlinear functions report refinement error against a
4097-node reference. Report NLL only for defined predictive densities.

## Phase 02 — physical observations

Run `python examples/functional_data.py` and `python -m pytest tests/functional`.
The two voltage curves are 1 + 2t and 2t over two seconds. Their areas
are 6 and 4 V s. The first curve has a missing interior reading.

Use `from robotorchan.functional import FunctionalData, resample_curves`.
Pass grid [m] and values [n,m,c] in the same floating dtype and device.
For [n,m], supply mask and variance in that shape too. Storage always
uses the trailing channel axis. Use one object per individual grid or
batch sharing coordinates. Keep predictors and responses separate.
Do not mutate the input tensors after validation. Split specimens before
choosing any data-dependent common grid.

* True marks observed values. False permits placeholders including NaN.
  Noise is pointwise variance in squared channel units, not standard deviation.
  Incomplete curves cannot be integrated directly. Complete curves use
  physical trapezoid weights, so the result has units of channel × coordinate.
* interpolate(grid) and resample_curves(batches, grid) return estimates
  [n,k,c] on at least two increasing target nodes. For each channel use
  (1−a)y_left + a y_right with a = (t−t_left)/(t_right−t_left) between
  consecutive observed nodes. This bridges even long gaps. Restrict target
  coordinates to the intersection of observed supports. No outside extension,
  automatic sorting, duplicate merging or unit conversion is performed.
  A resampled grid that omits a kink can change the area.
* Preserve original observations for fitting. Interpolated values share
  endpoint errors and are not independent measurements. Estimates carry
  neither an observation mask nor propagated noise. The example wraps them
  only to compute areas. Use different objects for different physical units.
* descriptor() is a JSON summary for discovery, not a reconstruction.
  Save data.state_dict() with torch.save and restore via
  FunctionalData.from_state_dict(torch.load(path, weights_only=True)).
  This restores observations, not model parameters or training history.
  No model or acquisition registry entry applies to these data containers.

## Phase 03 — choosing and fitting a finite representation

Run `python examples/functional_basis.py` and
`python -m pytest tests/functional/test_functional_basis.py`.
Use float32 or float64 coordinates in the original units. A sampled basis
belongs to one grid. Align individual grids explicitly before pooling curves.

```python
from robotorchan.functional import FunctionalBasis

# data is a FunctionalData batch on one physical grid.
basis = FunctionalBasis.piecewise_linear(data.grid, data.grid[[0, -1]])
scores = basis.transform(data.values.mT, mask=data.mask.mT, ridge=1e-5)
estimates = basis.inverse_transform(scores).mT
```

The final axis is the node axis for transform and the coefficient axis for
inverse_transform. Thus [n,m,c] becomes [n,c,m], then [n,c,r]. Transpose
back after decoding. The example fits a separate straight line per channel.
Keep quantities with different units separate when learning modes.

* piecewise_linear uses hat functions. bspline(grid, breaks, degree=3)
  clamps endpoints with repeated knots. Supply distinct physical breakpoints
  including both ends. A cubic spline with five breaks has seven coefficients.
  fourier(grid, harmonics=k) uses a constant followed by k sine/cosine pairs.
  It identifies both endpoints, so use it for periodic signals only.
* For sampled columns B and diagonal physical trapezoid weights W, gram
  returns BᵀWB. The squared distance between two decoded curves sharing a
  center is Δaᵀ gram Δa. This is a discrete approximation to the integral,
  including off-diagonal overlaps, not an exact continuous spline integral.
* transform minimizes the sum of w_j(y_j−μ_j−B_j a)² over observed nodes
  plus ridge times the squared coefficient norm. QR solves the augmented
  system with sqrt(ridge) I. Masked nodes contribute no residual and their
  weights are not redistributed. A positive penalty shrinks all coefficients
  including constants. With zero penalty rank deficiency raises an error.
  Coefficients are point estimates. Noise variance is not propagated.
* For complete training curves [n,m], fit_fpca centers across rows,
  calls OutputPCAReducer on centered data multiplied by sqrt(W), then
  divides learned columns by sqrt(W). Thus BᵀWB is identity up to roundoff.
  The retained squared score norm measures represented centered energy.
  Evaluate discarded energy on held-out curves as integrated squared residual.
  The ordinary PCA baseline weights sampled nodes equally. The example uses
  different ranks for splines and PCA, so it is not a fixed-budget ranking.
* fit_fpca returns a ready-to-use object. transform never refits it.
  Save basis.state_dict() and restore via FunctionalBasis.from_state_dict
  to preserve center, exact modes and grid. Keep units, training split and
  basis construction settings with the experiment. These fixed-grid tensors
  do not define a decoder at unseen nodes. This is a direct preprocessing
  API, not a GP or acquisition registry entry.

## Phase 04 — covariance over input functions

Run `python examples/functional_kernel.py` for an additive scalar and curve
GP with a held-out split. Run `python -m pytest tests/functional` for
numerical references. The example uses dimensionless inputs.

```python
from robotorchan.functional import FunctionalKernel
from robotorchan.models import SingleTaskGP

# Complete aligned observations [n,m,1] and scalar responses [n,1].
curve = FunctionalKernel(data.grid, derivative_scale=0.15)
model = SingleTaskGP(data.values[..., 0], train_Y, covar_module=curve)
model.fit()
posterior = model.posterior(test_curves)
```

Select complete columns with active_dims on the outer kernel. Reject missing
values upstream or explicitly align curves first. Pair-specific masks would
change the feature map across pairs and can destroy positive semidefiniteness.
Use one kernel per channel with its own physical scales. Sum kernels for
independent additive effects or multiply them for interactions. For categorical
columns use MixedSingleTaskGP with cont_kernel_factory as exercised in
tests/functional/test_functional_kernel.py. Each continuous block there
is one profile. Do not apply independent per-node normalization inadvertently.

For positive spacings h and nonnegative nodal importance w, let q be physical
trapezoid weights. The squared distance for a difference curve u is

    sum_i q_i w_i u_i² + s² sum_i ((w_i+w_{i+1})/2) (u_{i+1}−u_i)² / h_i.

The first term approximates weighted L2. The H1 term integrates the squared
slope of a piecewise linear interpolant over adjacent intervals only, with
no periodic wrap or boundary padding. s is derivative_scale in coordinate
units. Zero disables derivatives. A jump can dominate H1 on refined grids.
The test bounds absolute RBF covariance error by 0.00015 for a linear
profile on [0,2] at 33, 65 and 129 nodes. It gives no bound for arbitrary data.

FunctionalKernel maps each curve into scaled values and increments, then
applies a native base_kernel. Default isotropic RBF uses exp(−d²/(2ℓ²)).
Its lengthscale has units of amplitude times square root of domain length
for dimensionless w. Matérn allows less smooth response surfaces. LinearKernel
uses a scaled inner product. Separate ARD scales modify the physical metric.
The metric is fixed at construction, while native parameters and candidate
values support autograd. Grid mode uses O(m) feature storage per curve.

For coefficients use FunctionalKernel(gram=basis.gram). A symmetric PSD G
is factored as FFᵀ by eigendecomposition, with only roundoff-sized negative
eigenvalues clipped. A row a maps to aF. The resulting distances reproduce
those between decoded curves under the same quadrature and common center.
A linear inner product also requires matching centers. For region weights
or H1 use Z = curve.features(basis.matrix.T) and G = Z @ Z.T. Coefficients
from a truncated representation omit residuals. Align and freeze the training
basis before using it for new candidates.

Configuration kind kernel, type FunctionalKernel, version 1 accepts params
such as `{"grid":{"$ref":"nodes"},"derivative_scale":0.15}` or
`{"gram":{"$ref":"G"}}`. Supply exactly one metric at construction.
A nested base_kernel accepts a native kernel descriptor. Preserve physical
coordinates, units and feature ordering alongside the model state. Rebuild
the same architecture before loading buffers and learned hyperparameters.

## Phase 05 — scalar response from profiles and settings

Run `python examples/functional_input_gp.py` and
`python -m pytest tests/functional/test_functional_input_gp.py`.
The example holds out six entire profiles. For the linear profile
f(t) = (1−t)a + tb over [0,1], the exact response is (a+b)/2 + 0.4s
for scalar setting s. The two representations use the same split and
quadrature. The second example adds a quadratic channel and a material grade.

```python
from robotorchan.functional import make_functional_input_gp, pack_functional_inputs

model = make_functional_input_gp(train_profiles, train_Y, covariates=train_settings)
model.fit()
query = pack_functional_inputs(test_profiles, test_settings)
posterior = model.posterior(query)
```

* Use FunctionalData [n,m,c] for complete curves or pass a tensor
  [n,r,c] with gram=basis.gram for coefficients. The final channel axis
  may be omitted for one channel. Use a common grid or shared basis across
  channels. Estimate any learned basis on the training split only.
  For a fitted basis, transform data.values.mT and transpose back.
* The model receives [settings, channel 0 nodes, channel 1 nodes, ...].
  Pass cat_dims as zero-based column indices in the settings matrix alone.
  Query packing preserves gradients. Keep grid, units, mode order and
  channel labels identical at prediction time. Native tensors cannot
  detect a reordered grid. For batch prediction reshape packed rows to
  [...,q,d+c*m]. Supply train_Y and optional response variance [n,1].
* The continuous kernel sums an ARD RBF on noncategorical settings and
  one physical RBF per channel with separate learned lengthscales.
  MixedSingleTaskGP adds native categorical effects and interactions.
  For a different kernel, compose FunctionalKernel directly as in Phase 04.
  These helpers add no model type. Configuration uses existing SingleTaskGP,
  ScaleKernel and FunctionalKernel descriptors, verified in the rebuild test.
* A posterior without observation_noise gives latent response uncertainty.
  These fits condition on fixed predictors. They do not propagate sensor
  variance or coefficient estimation error. Validate calibration separately.
* LogExpectedImprovement optimizes the setting and endpoint coefficients
  in [0,1] before decoding. Linear interpolation respects these bounds.
  Bounding arbitrary FPCA scores does not guarantee feasible trajectories.
  This is a one-step proposal for an analytic example.

## Phase 06 — curves as responses

Run `python examples/functional_output_gp.py` and
`python -m pytest tests/functional/test_functional_output_gp.py`.
The example holds out two complete designs and evaluates 33 coordinates.
The sparse and complete experiments have different observation budgets.
Their RMSE values are checks on the implementation, not a method ranking.

### Irregular grids and partial measurements

```python
from robotorchan.functional import coordinate_posterior, make_functional_output_gp

model = make_functional_output_gp(train_X, measurements)
model.fit()
posterior = coordinate_posterior(model, test_X, query_grid)
mean, variance = posterior.mean, posterior.variance
```

Supply one FunctionalData batch or a sequence in design order, one or more
rows per block. Each block can have its own grid. Units, domain and channel
order must match. Choose channel explicitly for multi-channel data. Only
observed rows for this channel enter the fit. A single observation suffices
per design if the grid has other masked nodes. Supply known variances for
all blocks or none. Conditional measurement errors are independent; the
latent GP correlates observations along a curve and across designs.

A scalar SingleTaskGP maps (x,t) to y. Its default ARD RBF factors across
design and coordinate dimensions, with the same coordinate scale at every
design. Use an appropriate nonseparable kernel on the packed rows for
design-dependent correlation lengths. Exact training can cost O(N_obs³)
time and O(N_obs²) storage. Use consistent scaling for train and query
coordinates. Configuration can rebuild SingleTaskGP using raw_train_X,
raw_train_Y and raw_train_Yvar when present. Preserve original grids, masks,
units, channel and design grouping separately from these observed rows.

For test_X [...,q,d] and physical query_grid [k], the helper queries all qk
pairs together. It reshapes the mean and retains the full lazy covariance
in design-major order. Latent draws have shape [S,...,q,k]. Query coordinates
need not coincide with training nodes. The default bounds check uses the
global observed coordinate range, not local coverage at each design.
Set allow_extrapolation=True only for deliberate coordinate extrapolation.
This helper is for prediction. Acquisitions operating on designs alone must
account for coordinate expansion before calling the scalar model.

### Fixed grid and basis

```python
from robotorchan.functional import FunctionalBasis

basis = FunctionalBasis.fit_fpca(grid, train_Y, n_components=2)
low_rank = make_functional_output_gp(train_X, measurements, basis=basis)
low_rank.fit()
curve_posterior = low_rank.posterior(test_X)
```

Here measurements is a single complete batch on grid and train_Y is its
selected [n,m] training channel. The ReducedGP adapter snapshots the basis
and uses independent coefficient GPs. The existing LinearOutputPosterior
decodes joint samples and marginal variances. For decoder B, mean μ and
coefficients a, the curve is μ + Ba with covariance B Cov(a) Bᵀ.
Samples at different nodes thus share coefficient draws. Querying new
coordinates requires the coordinate route. Explicit node noise cannot be
passed through as independent coefficient noise. The fixed-basis posterior
excludes discarded modes, basis estimation error and interpolation error.
Recreate the same architecture and training data before loading model state.

### Structured and correlated alternatives

The example uses KroneckerMultiTaskGP on complete coefficient vectors
with posterior_mode="exact". Decode full latent draws through the basis
to retain off-diagonal coefficient covariance. The independent variance
formula does not apply. Complete [n,m,c] tensor observations with genuine
channel and coordinate axes can use HigherOrderGP directly. The regression
test checks [n,3,2] to [q,3,2]. No added singleton dimension, missing-grid
support or arbitrary coordinate lookup is assumed for that route.

## Phase 07 — predicting a response curve from an input profile

Run `python examples/function_to_function.py` for two observation designs
and `python -m pytest tests/functional/test_function_to_function_gp.py`
for posterior, gradient, configuration and shape checks.

The dimensionless thermal example uses a ramp f(t) = a + bt, initial
temperature s and time constant τ = 0.25. The solution of τy′ + y = f
with y(0) = s is a + b(t−τ) + (s−a+bτ) exp(−t/τ). The example splits
24 trajectories into 18 training and six held-out cases before fitting
any modes. It evaluates root mean integrated squared error on [0,1].
These are whole-profile predictions with the entire forcing available.
They do not enforce causal dependence on historical observations alone.

### Complete response grid

```python
from robotorchan.functional import (
    FunctionalBasis,
    make_function_to_function_gp,
    pack_functional_inputs,
)

encoder = FunctionalBasis.piecewise_linear(u, u[[0, -1]])
decoder = FunctionalBasis.fit_fpca(t, responses.values[..., 0], 3)
model = make_function_to_function_gp(
    profiles,
    responses,
    covariates=settings,
    input_basis=encoder,
    output_basis=decoder,
)
model.fit()
query = pack_functional_inputs(new_profiles, new_settings)
posterior = model.posterior(query)
```

Here profiles and responses are separate FunctionalData objects with paired
rows. The example uses 17 nonuniform input nodes and 25 output nodes. The
two input hat functions and three output FPCA modes need not match.
The returned ReducedGP models independent output coefficients. Its decoded
posterior conditions on the selected basis. It omits truncation error and
input measurement uncertainty. Supply the original input nodes at prediction
time, even for projected models. Preserve channel order, units and grid.

For input basis B and physical trapezoid weights W, factor sqrt(W) B = QR.
The kernel projects each weighted row onto Q. The squared Euclidean
distance equals Δaᵀ Bᵀ W B Δa for weighted least-squares coefficients a.
A common center cancels in the difference. Components outside the span
have no effect. The basis must have full column rank. Fitted directions
and the response decoder are copied into model buffers. No refitting is
performed at query time. Without an input basis the full grid L2 metric
is used. The kernel adds channel-specific RBF terms and an optional ARD
term for continuous settings. It does not encode categories or interactions
between settings and profiles.

### Partial or irregular responses

```python
from robotorchan.functional import coordinate_posterior

model = make_function_to_function_gp(profiles, blocks, covariates=settings)
model.fit()
posterior = coordinate_posterior(model, query, t)
```

Omit output_basis for a SingleTaskGP on observed rows. The profile and
settings kernel is multiplied by an RBF on the appended response
coordinate. Each block may have a different grid, mask and known observation
variance under the Phase 06 rules. Select one output channel when needed.
Complete inputs are required. The example observes only six response nodes
per training profile in this route, so the two errors are not a fair ranking.
The unprojected single-channel model can be rebuilt with existing
SingleTaskGP, ScaleKernel, ProductKernel, FunctionalKernel and RBFKernel
configuration entries. Recreate the projected route with its original
basis objects and training tensors before loading its state.

For both routes reshape packed rows to [...,q,d+c*m] for d settings,
c channels and m input nodes. Posterior means and variances have shape
[...,q,k] and draws [S,...,q,k] for k output nodes. The test checks
vectorized means against individual predictions and differentiates through
settings and input trajectories. Joint draws on dense output grids may
require numerical jitter when the covariance is nearly singular.

## Phase 08 — joint posterior and uncertainty checks

Run `python examples/functional_uncertainty.py` for correlated coefficients
and `python -m pytest tests/functional/test_functional_uncertainty.py`
for analytic and Monte Carlo references.

```python
from botorch.sampling.get_sampler import get_sampler
from robotorchan.functional import curve_covariance
import torch

coefficients = model.posterior(query)
curves = basis.restore_posterior(coefficients)
draws = get_sampler(curves, sample_shape=torch.Size([4096]), seed=17)(curves)
joint = curve_covariance(curves)
```

Here model predicts coefficients, for example KroneckerMultiTaskGP with
posterior_mode="exact". A ReducedGP built by make_functional_output_gp
already returns decoded curves. Do not decode a second time. The new
basis method accepts standard GPyTorchPosterior instances. Structured
posterior subclasses may expose sampling distributions with different
covariance semantics and are deliberately excluded from this conversion.
No extra model configuration or registry entry is required.

For q designs, r coefficients and m nodes, write the decoder matrix as B
with shape [m,r]. If C_ij is the coefficient covariance between designs i
and j, the full output block is B C_ij Bᵀ. The mean is μ + B E[a_i].
Dropping off-diagonal coefficient terms changes even the pointwise
variances. For standard Gaussian multitask posteriors, variance uses the
within-design r by r blocks with no added jitter. Legacy non-Gaussian
linear reducers still require independent coefficient marginals.

The mean is [...,q,m] and joint draws are [S,...,q,m]. One channel is
predicted at a time. Append a singleton axis for [...,q,m,1] display.
The dense diagnostic orders nodes within each design, so entry (i,u)
has flat index i*m+u regardless of latent task layout. It costs quadratic
storage in q*m. Use joint draws for large grids. Sampling decodes latent
draws directly and avoids factoring a singular restored covariance.
The decoder preserves the native base sample shape for common random
numbers, including automatic sampler selection, IID and Sobol normals.

### Which uncertainty is included?

The default forecast conditions on fixed transforms. It omits discarded
modes, basis estimation and interpolation errors. Starting from a latent
posterior, curve_covariance optionally adds a caller-supplied symmetric
PSD residual_covariance [...,q*m,q*m] and independent node measurement
observation_variance [...,q,m]. Both contributions are independent of
the latent process and of one another. Estimate any residual model using
separate data. Adding these terms changes only the reported covariance,
not posterior draws. Avoid double counting observation noise. Requesting
observation_noise=True on a coefficient model propagates coefficient
noise through B and can correlate errors across nodes.

### Conditioning and validation

For an observed coordinate, the updated covariance is
K − K_:o (K_oo + noise)⁻¹ K_o:. The test conditions the underlying
scalar model on a packed (design, coordinate) row, compares with this
formula, and checks that coordinate_posterior preserves fantasy batches.
The input to fantasize is a proposed observation row, not an entire
design. For a reduced model pass complete curves to condition_on_observations.
Explicit per-node noise on that path remains unsupported. The checks
cover learned-noise fantasies, not arbitrary structured fantasies.

The finite Gaussian reference uses both task layouts, two batches,
q=1 and q=3, and a nonzero cross-coefficient covariance. Tests compare
against the dense Kronecker projection, check PSD and reproduce samples
from the same latent base draws. The 4096-draw Sobol covariance check
uses absolute tolerance 0.012 on this normalized fixture only.

## Phase 09 — scoring posterior curves

Run `python examples/functional_objective.py` for a synthetic two-peak spectrum
and `python -m pytest tests/objectives/test_curve_objective.py` for references.
A scalar objective consumes one joint draw at a time. Reduce nodes and
channels, preserving the sample, batch and candidate axes.

```python
from botorch.acquisition.logei import qLogExpectedImprovement
from robotorchan.acquisition import BoTorchObjectiveBridge
from robotorchan.objectives import CurveObjective

utility = CurveObjective.from_target(target)
bridge = BoTorchObjectiveBridge(model=model, objective=utility)
acquisition = qLogExpectedImprovement(
    bridge.model, objective=bridge.objective, best_f=utility.score_data(train).max()
)
```

Use a complete single-row FunctionalData target and a GP whose posterior
is already decoded on the same grid. For a coordinate GP, evaluate draws
from coordinate_posterior explicitly. Its underlying scalar model predicts
individual node values and cannot receive this curve objective directly.
The example uses a fixed basis and noiseless best observed utility. For
noisy measurements consider qLogNEI. A nonlinear loss on Gaussian draws
generally has a non-Gaussian distribution, so scalar analytic EI is unsuitable.

### Direction and physical meaning

All metrics follow maximization. With grid t, channel y, target r and
nonnegative quadrature weights w, the channel scores are:

| metric | score |
|---|---|
| ise (default) | −Σ w (y−r)² |
| l1 | −Σ w abs(y−r) |
| rmse | −sqrt(Σ w (y−r)² / Σ w) |
| area | Σ w y, signed area |
| energy | −Σ w y² |
| roughness | −Σ (Δy)² / Δt on adjacent cells |
| peak_height | largest sampled value |
| peak_position | coordinate of the first maximum, or soft location |
| violation | negative integrated positive excess above upper or below lower |

The default weights are physical trapezoid weights. Optional weights [m]
multiply the nodal integrand. Supply band [left,right] or sorted,
non-overlapping intervals [b,2] for integrated metrics. Partial cells
integrate the linear interpolant of the weighted nodal integrand. This is
not exact integration of a squared interpolated signal. A voltage ISE
on a time grid in seconds has units V² s; RMSE has units V. Peak position
has coordinate units. Hard argmax has no useful location gradient. Positive
temperature in signal units uses the softmax-weighted mean node location,
which depends on node density. Maxima, absolute errors and positive parts
have kinks. Roughness uses piecewise linear slopes without end wrapping.

For multiple channels flatten [...,q,m,c] to [...,q,m*c] in node-major
order. Supply explicit nonnegative channel_weights [c] and target or
bounds [m,c]. Scores are summed after channel weighting, without further
normalization. Convert units or nondimensionalize before combining unlike
measurements. Use GenericMCMultiOutputObjective to stack distinct scores
from the same draws when tradeoffs should remain separate.

### Uncertainty and envelopes

For one channel E[ise(Y)] = ise(E[Y]) − Σ w Var(Y). The example compares
this identity with Monte Carlo estimates. Target noise is not added.
Use from_target and score_data to validate declared units, names, grid
and complete observations. Raw sample tensors carry no unit labels.
Configuration kind objective, type CurveObjective accepts grid and target
tensor references and the same metric parameters. Preserve metadata with
the dataset and reconstruct with the same metric and temperature.

For a violation objective, band_residual(draws) returns the largest signed
residual over **all** nodes and channels, independent of score weights and
integration bands. Pass the bound method as a BoTorch sample constraint.
The fraction of draws with residual ≤ 0 estimates simultaneous feasibility
on this grid. Multiplying pointwise probabilities discards dependence.
Neither pointwise intervals nor this discrete estimate guarantee continuous
coverage or safety between nodes.

## Phase 10 — inverse design and profile search

Run `python examples/functional_bo.py` and
`python -m pytest tests/functional/test_functional_bo.py`.
Import make_curve_improvement, optimize_acqf and optimize_profile_acqf
from robotorchan.optim. These helpers compose native BoTorch acquisitions
with the existing functional models.

### Matching a measured response

Use make_curve_improvement(model, objective) with a fitted fixed-grid GP
and a CurveObjective on its output grid. Each joint posterior draw yields
one utility per candidate. For noiseless observations the incumbent b is
the maximum utility of the original measured curves, including any residual
outside the fitted basis. LogEI uses a smooth log approximation to the
expected positive part of maxᵢ U(Yᵢ) − b. For noisy=True, qLogNEI instead
draws a new incumbent jointly with the candidates at every sample. Keeping
all baseline designs and disabling root caching accommodates reduced-rank
decoders at higher sampling cost. Pass pending designs in model coordinates.
Use a positive temperature for peak position. Coordinate observations with
missing nodes require a separate choice of common grid and baseline.

For ordinary designs call optimize_acqf directly. The example starts from
seven settings, measures the selected design and refits the basis and GP
three times. The logged error is the best measured integrated squared
distance. Acquisition values are log scores and have different units.

### Designing an input ramp

For a scalar GP on measured utilities use qLogExpectedImprovement directly.
For a paired GP on complete responses use make_curve_improvement. Both
models must accept the same packed input layout as pack_functional_inputs.
Use a single input channel and the original training grid for the basis.

Pass optimize_profile_acqf(acq, bounds, basis, q=2) a [2,d+r] box for d
settings followed by r coefficients. Each acquisition evaluation decodes
the last r columns to u = μ + Ba, so gradients propagate through B. Search
is joint over q continuous designs. Integer and categorical settings use
integer_dims and categorical_values with q=1. One-shot acquisitions with
auxiliary variables are unsupported.

For optional profile_bounds [2] or [2,m], every node contributes inequalities
Bⱼ a ≥ lowerⱼ − μⱼ and −Bⱼ a ≥ μⱼ − upperⱼ. Native optimization uses
these constraints for initialization and search. Recheck controls and
decoded nodes within absolute tolerance 1e-6 without clipping. Node limits
alone give no general guarantee between nodes. Within-batch duplicates
(maximum absolute packed difference ≤ 1e-7) raise an error. Replication
of an earlier experiment remains possible.

SearchResult.candidates contains [settings, nodes] in model coordinates.
Read settings, coefficients, profiles and grid from metadata for execution.
In the thermal example both policies start from the same 18 experiments.
Each independently measures two batches of two ramps, retaining measured
curves for the next fit. The simulator assumes linear interpolation between
two endpoints. A single seed illustrates the data flow and cannot establish
a performance ranking.

## Phase 11 — active learning on curves

Run `python examples/functional_al.py` and
`python -m pytest tests/functional/test_functional_al.py`.
Import qFunctionalVariance from robotorchan.acquisition.active_learning.functional.
Use the direct BoTorch API with a fitted Gaussian model.

### Which experiment reduces uncertainty?

With no reference_points, the local criterion sums trapezoidal integrals
of latent point variances at the proposed designs and divides by total cost.
This is a trace with physical weights. Integrating a random curve before
taking its variance would include cross terms. Local scoring can favor
redundant designs. Prefer global reduction for simultaneous measurements.

Supply reference_points [r,d] to measure the expected reduction in that
population. Choose a representative population before optimizing. The
reference_weights are normalized to sum to one. Physical grid weights and
optional channel_weights retain their scale. For a candidate set A and
reference outputs R, let K be their latent covariance after conditioning
on completed observations. For independent measurement variances D, solve

    L Lᵀ = K_AA + D
    L Z = K_AR
    gain = Σ_j w_j Σ_i Z_ij²

This equals the drop in integrated posterior variance at fixed model
parameters. Gaussian conditional covariance is independent of the measured
values, so no fantasy draws are required. Apply the same conditional update
for pending readings before evaluating A, excluding their cost and gain.
Use set_X_pending(points, mask) to replace both together. Supply positive
noise_variance in squared response units, scalar or one per packed output.
A scalar cost is per experiment, a vector charges each selected reading.
Both criteria divide the combined utility by the combined cost.

### Observation choices

- Full curves use fixed-grid basis posteriors or coordinates=True for a GP
  fitted on augmented design and coordinate rows. Optimize with optimize_acqf.
- Partial curves use a boolean X_evaluation_mask [q,m*c] in node-major order.
  True selects a reading. For finite designs, measurement_scores(pool,
  observed=mask) ranks individual design, node and channel choices in one
  pass. Flatten FunctionalData.mask over the last two axes. The observed
  mask excludes readings and the fitted GP supplies their information.
  Pending rows are matched exactly. Use unique pool designs. Decode the
  winning output index with divmod(index, c). Only reveal that reading, then
  update the training data and refit. The example repeats this twice.
- For independent sensor GPs, qDecoupledActiveLearning selects rows per
  sensor and combines component utilities with explicit weights. Its mask
  selects models. Use joint packed covariance for correlated channels.
- For a scalar response to an input profile, omit grid, pass reference
  profiles in packed model coordinates and call optimize_profile_acqf.
  A paired model instead uses the response grid and the same input decoder.

The implementation materializes joint covariance over designs, reference
points and pending rows. Memory grows quadratically in total scalar outputs.
Use small representative sets. Non-Gaussian posteriors, zero measurement
variance and updates of hyperparameters inside a proposed batch are outside
this analytic calculation. The example illustrates acquisition decisions,
without estimating a performance advantage over random sampling.

## Phase 12 — physical limits, joint band risk and Pareto trade-offs

Run `python examples/functional_constraints.py` and
`python -m pytest tests/functional/test_functional_constraints.py`.
The example designs a dimensionless triangular input and models its complete
response. Both the time axis and the response use normalized units.

### Constraining the experiment before measurement

For a profile u = μ + Ba on a strictly increasing grid t, every linear
measurement H gives Hμ + HBa. Subtract Hμ from each limit and constrain
the coefficients a, leaving ordinary setting columns free. Use the following
keywords with optimize_profile_acqf.

| Argument | Shape | Physical quantity |
|---|---|---|
| profile_bounds | [2] or [2,m] | Values at the nodes |
| slope_bounds | [2] or [2,m−1] | (uⱼ₊₁ − uⱼ)/(tⱼ₊₁ − tⱼ) |
| integral_bounds | [2] | Signed area from trapezoidal quadrature |
| fixed_endpoints | Pair | Exact first and last values, None frees either end |

The first row gives lower limits, the second upper limits. Use a zero
lower slope limit for a nondecreasing profile. Area has units of value
times coordinate. Squared energy is a separate nonlinear quantity.
The solver receives native equality and inequality constraints. After
decoding, the optimizer checks the physical quantities again with absolute
tolerance 1e-6. Inspect metadata entries slopes and integral before execution.

For linear interpolation between these nodes, secants give the segment
slopes and trapezoids integrate exactly. A smooth basis evaluated on a
coarse grid can overshoot or turn between nodes. Include every break point
of a piecewise linear controller. Validate the actual actuator trajectory
separately if its interpolation rule differs.

### Matching a target with less energy

CurveMultiObjective from robotorchan.objectives stacks utilities evaluated
on each shared draw. A draw [S,...,q,m*c] gives [S,...,q,k] for k metrics.
The example maximizes negative integrated squared error and negative
integrated response energy. The hypervolume reference is in these same
maximization coordinates. Keep it fixed across comparisons. The model
returns decoded curves and the acquisition uses the original training
designs, with root caching and baseline pruning disabled.

For a violation CurveObjective, pass constraints=[band.band_residual] to
qLogNoisyExpectedHypervolumeImprovement. This weights improvement using
sample feasibility. An explicit probability threshold requires another
check. Draw a fresh joint posterior sample at the proposal and call
band.band_chance_residual(draws, max_probability=0.05). Accept nonpositive
results only. Each draw contributes one event if any node or channel
violates the band. With joint_batch=True, a breach at any proposed design
also counts as one event. The default returns separate residuals per design.
Use a single leading sample dimension. Positive temperature smooths the
event indicator for gradients. Recheck with temperature=None for counts.

The example tests a latent response using 512 draws. Zero observed breaches
cannot establish zero risk. Include the measurement noise model in the
draws when the specification concerns noisy readings. The test applies
only to the chosen nodes. Reassess the band on actual observations, exclude
infeasible rows, then compute the nondominated set and its hypervolume.
A single seed tests these operations without estimating relative performance.

## Phase 13 — physical trajectories, delayed readings and uncertainty

Run `python examples/functional_physics.py` and
`python -m pytest tests/functional/test_functional_physics.py`.
The example forecasts temperature rise for two fixed step amplitudes.
All responses are in kelvin (K) and time is in seconds (s).

### Physical mean and residual process

Use mean_module=PhysicsMean(physical) in make_functional_output_gp or
make_function_to_function_gp in coordinate mode. The mean receives a
packed design with the response coordinate appended, and returns one
value per row. In the paired model the design contains ordinary settings
followed by the input profile. Only include input values known at decision
time. A planned schedule and the realized trajectory have different
availability times.

The example uses a first-order step response A(1 − exp(−t/τ)), τ = 1 s.
The temporal Matérn kernel times a kernel on A models residual correlations.
The residual can depart from the physical equation. Providing a mean
disables automatic outcome standardization, keeping measurements and the
mean on the same scale. Use measurement variances in K². Omitting the
mean retains the existing model defaults. A coefficient GP needs its own
projected mean and rejects this coordinate option.

### Time and observation boundaries

The forecast origin is 2 s. Point labels arrive 0.15 s after measurement.
rolling_origin_splits excludes any label arriving at or after the origin,
including the 1.9 s point reading. The separate area sensor reports at
1.95 s over [0, 1.9] s for the first setting only. Its error is assumed
independent of point measurement errors. Never reuse a numerical integral
of the training readings as an independent sensor. The example generates
the simulated sensor from the latent signal. Only held-out truth enters the
forecast error calculation. Extrapolation requires explicit opt-in.

### Integral observations and derived metrics

Import curve_integral_moments and condition_on_curve_integrals from
robotorchan.functional. Supply joint single-channel Gaussian trajectories
[...,q,m] on a shared physical grid [m]. An interval=(start,end) includes
both node indices. Trapezoidal weights are recomputed on that subgrid.
For measurements on k chosen designs, indices [k] selects rows of the
integration matrix H. Give readings and strictly positive independent
noise variances as [...,k] in K s and (K s)². Metadata labels do not
convert units. Changing seconds to milliseconds scales the area by 1000
and its variance by 1000000.

With latent mean μ and covariance K, the area moments are Hμ and HKHᵀ.
For measurement z and diagonal noise R, solve with S = HKHᵀ + R.

    μ_updated = μ + KHᵀ S⁻¹ (z − Hμ)
    K_updated = K − KHᵀ S⁻¹ HK

The implementation uses Cholesky solves and preserves correlations across
designs and times. Query historical and forecast nodes together before
conditioning. The update returns a new posterior for that query with
fixed hyperparameters. Later model.posterior calls do not retain it.
Dense covariance requires quadratic storage in q times m.

For the future interval [2,3] s, the example reports exact moments of the
trapezoidal areas and a central 90% interval for the first trajectory's
grid maximum. propagate_uncertainty treats 2048 joint posterior paths as
explicit scenarios. Each path contributes one peak. These are latent
predictions conditional on the model, with no future instrument noise.
The grid maximum can miss an inter-node peak. A single synthetic holdout
illustrates prediction and cannot establish calibration or general accuracy.

## Phase 14 — fidelity, resolution and observation cost

Run `python examples/functional_multifidelity.py` and
`python -m pytest tests/functional/test_functional_multifidelity.py`.

### What changes between measurements?

Pass data_fidelity=1 for designs [setting, fidelity] in
make_functional_output_gp. The index refers to the original design
before the physical response coordinate is appended. The native
SingleTaskMultiFidelityGP uses a normalized fidelity in [0,1], with 1
as the target. Keep queries in this domain as well. Use coordinate mode
with the native fidelity kernel and one selected channel. Data fidelity
here represents systematic simulator bias. Choose it from physical
knowledge of the data source.

Each FunctionalData block supplies its own grid, mask and optional
measurement variance. The GP receives exactly one row per observed
reading. Missing values have no likelihood term. A three-node measurement
at fidelity 1 can cost less than a full measurement while retaining the
same physical response model. A coarse grid can alias oscillations even
at fidelity 1. In the test, sampling sin(4πt) at quarter intervals misses
all oscillations and interpolation incurs integrated squared error 0.5
on the nine-node grid.

### Choosing an experiment

Import CurveKnowledgeGradient and qFunctionalVariance from
robotorchan.acquisition.active_learning.functional. Use a common evaluation
grid covering all proposed readings and a boolean mask [1,m] per action.
For distinct measurement nodes include them in the grid and evaluate the
target there. Keep reference designs at fidelity 1. For each available
instrument fix its fidelity and mask, quote its full cost including setup,
and compare the resulting scores across instruments. Do not divide again.

- BO uses CurveKnowledgeGradient with one candidate per t-batch and a
  finite decision set. At each decision the expected integrated loss is
  the trapezoidal integral of squared mean error plus latent variance.
  Draw Sobol normal innovations for the selected noisy measurements.
  Gaussian conditioning updates all decision means and variances together.
  Compare each fantasy's optimal loss with the loss of retaining the current
  decision under that same fantasy. Averaging this difference and dividing
  by cost estimates the expected benefit of changing the decision per unit
  cost. This criterion assumes fixed GP parameters during lookahead,
  independent positive sensor variances and no pending observations.
- AL uses qFunctionalVariance with coordinates=True, reference_points and
  X_evaluation_mask. It evaluates integrated variance reduction at the
  high-fidelity population per unit cost. Both policies exploit covariance
  between measured nodes and target curves.

### Equal-budget synthetic comparison

Each policy starts with two complete target curves at settings 0 and 1.
The budget of 12 includes these initial 8 units. Action IDs 0, 1 and 2
denote nine target readings (4 units), three target readings (2 units)
and five biased readings at fidelity 0.25 (1 unit). The history pairs
setting indices with action IDs. The simulator is deterministic and
the GP assumes a variance of 0.001 per reading. The interpolation
comparator treats interpolated low-fidelity values as additional readings,
which can overstate precision. The other policies use only observed values.

After every purchase refit the model. Report integrated RMSE on eight
held-out midpoint settings and simple regret of the recommended decision
against the best of nine settings. Both use the high-fidelity simulator.
Oracle scoring is offline and does not feed training. In one CPU run with
seed 17 for fantasies the results were

| Policy | Spent | RMSE | Regret |
|---|---:|---:|---:|
| Full target only | 12 | 0.03592 | 0 |
| Interpolation | 12 | 0.01527 | 0.000798 |
| Joint BO | 12 | 0.02324 | 0 |
| Joint AL | 12 | 0.01877 | 0.000798 |

The selected actions can vary with numerical optimization. These small
runs exercise budget accounting and two different evaluation criteria.
They cannot establish a ranking across problems.

## Phase 15 — scaling trajectory models

Run `python -m pytest tests/functional/test_functional_scaling.py`.
Use the public helpers in robotorchan.functional.

### Choosing a representation

For sparse observations, pass inducing_points to make_functional_output_gp
in coordinate mode. A positive integer requests native inducing allocation.
For large data supply explicit [r,d+1] locations with the response coordinate
last to avoid an expensive allocation pass over all training rows. Normalize
physical inputs consistently and cover the training domain. The existing
SingleTaskVariationalGP learns the observation noise. Fit with
`model.fit(epochs=10, batch_size=256)`. Minibatching controls ELBO steps.
Training inputs and targets still reside in memory. Known per-row variances,
basis reduction and data fidelity cannot be combined with this switch.

For aligned complete curves, fit FunctionalBasis.fit_fpca on training rows
only. Pass the frozen basis to make_functional_output_gp for independent
scores or train KroneckerMultiTaskGP on basis.transform(y) for correlated
scores. For the latter use posterior_mode="exact" with basis.restore_posterior.
Compression discards unrepresented variation. High retained variance alone
does not establish accuracy for moving peaks or narrow tolerance bands.

### Memory and sampling contracts

- check_curve_covariance_size(shape, dtype, max_bytes) counts one dense
  covariance for a mean shaped [...,q,m]. Multiply the leading batch size
  by (q m)² and the element size. For 512 curves of length 129, a single
  double precision matrix would occupy 32.50 GiB.
- Set max_covariance_bytes on coordinate_posterior to reject an oversized
  joint query before constructing coordinate rows. curve_covariance and
  condition_on_curve_integrals also accept limits. The check covers one
  matrix only. Additional factors, caches, gradients, workspaces and model
  parameters can raise process memory substantially. No default cap applies
  to library calls. The benchmark uses 256 MiB for the exact coordinate
  training matrix preflight and each coordinate query.
- iter_curve_marginals(model, X, chunk_size=4, grid=t, node_chunk_size=32)
  yields mean and variance pairs in design order without gradients. Consume
  each block immediately for bounded output storage. Supply basis instead
  of grid to decode coefficient predictions. Omit both for a model already
  returning complete curves. Node splitting applies to coordinate models.
- A joint draw requires one joint posterior. Concatenating separate random
  draws destroys dependence between blocks. Use joint draws for maxima,
  simultaneous feasibility and batch acquisitions. For linear area moments
  curve_integral_moments projects the integration weights into coefficient
  space, preserving cross-design covariance. Its byte limit then applies to
  the latent covariance [...,q r,q r] for rank r. Conditioning an entire
  curve on an area reading still requires dense decoded covariance.

### CPU measurements

Run each method in a fresh process, for example
`python examples/functional_scaling.py basis --n 512 --m 129 --rank 8 --q 4`.
The CLI accepts exact, variational, basis and structured. The structured
method models correlated FPCA coefficients. The flag --c repeats independent
channels sequentially, --q controls the prediction block size and --limit
sets the coordinate preflight in bytes. Rank applies only to compressed models.

Linux CPU, AMD EPYC 9V74, one Torch thread, Python 3.12.16, torch 2.8.0+cpu,
BoTorch 0.18.1, GPyTorch 1.15.2 and linear_operator 0.6.2. Seed 17.
Each run fits a nine-harmonic synthetic response in float64. Fit includes
construction and compression. Prediction includes both marginal moments
at 16 test designs. Error is the square root of mean integrated squared
error across designs and channels. Linux peak RSS includes the interpreter
and imported libraries. The benchmark reports null RSS outside Linux.
The exact and compressed fits use at most 15 optimizer iterations.
The variational fit uses 32 Sobol inducing sites and 10 epochs. These
single cold runs have different training budgets and no tuning.

| Method | n × m × c | Rank | q | Fit s | Predict s | Peak MiB | RMSE |
|---|---|---|---|---|---|---|---|
| exact | 32 × 33 × 1 | — | 4 | 6.165 | 0.220 | 462.1 | 0.000394 |
| variational | 32 × 33 × 1 | — | 4 | 1.221 | 0.012 | 395.3 | 0.094425 |
| basis | 32 × 33 × 1 | 2 | 4 | 0.581 | 0.017 | 374.2 | 0.014854 |
| structured | 32 × 33 × 1 | 2 | 4 | 0.620 | 0.014 | 375.4 | 0.015266 |
| variational | 128 × 65 × 1 | — | 1 | 3.233 | 0.114 | 396.3 | 0.059744 |
| structured | 128 × 65 × 1 | 8 | 1 | 3.839 | 0.268 | 481.4 | 0.006637 |
| basis | 128 × 65 × 3 | 8 | 1 | 2.010 | 0.244 | 392.1 | 0.000236 |
| basis | 512 × 129 × 1 | 8 | 4 | 10.656 | 0.297 | 539.2 | 0.000167 |

## Phase 16 — factories, configuration and experiment replay

Use `describe_component(kind, name)` for aliases and capabilities,
`configuration_schema(kind, name)` for the version 1 parameter contract and
`configuration_coverage(kind)` for direct coverage. The functional integration
tests exercise all three model IDs and all three acquisition IDs below.
Builder aliases resolve to the same entries and do not increase coverage.

| Kind | Canonical ID | Builder alias | Runtime contract |
|---|---|---|---|
| model | FunctionalInputGP | make_functional_input_gp | Functional inputs and scalar responses |
| model | FunctionalOutputGP | make_functional_output_gp | Settings and curve responses |
| model | FunctionToFunctionGP | make_function_to_function_gp | Functional inputs and outputs |
| acquisition | CurveImprovement | make_curve_improvement | Decoded curves and CurveObjective |
| acquisition | qFunctionalVariance | — | AL with matching posterior and grid mode |
| acquisition | CurveKnowledgeGradient | — | Coordinate model, fixed decisions, q=1 |

Pass native objects to `create_model` or `create_acquisition` directly.
For configuration, resolve `{"$ref": "key"}` using the caller's reference
mapping. Keep tensor data and fitted transforms outside JSON. FunctionalKernel
and CurveObjective have separate contracts. For workflow checks use
`structured_output=True` for a curve response with scalar utility. Grid
locations are correlated observations of one response. A conditional result
requires checking the actual grid, units, basis or coordinate representation
and posterior before optimization.

Run `python examples/functional_workflow.py` in an installed checkout. The
example builds `robotorchan.workflow.functional.FunctionalStudy` using kind
`functional_study`, type `FunctionalStudy`, nested SearchSpace and references
to a target FunctionalData and a fixed FunctionalBasis. Use a physical basis
or one fitted on prior training data. This adapter assumes continuous bounds,
CPU float64, one complete channel on a common grid, no supplied measurement
variance and one outstanding trial. After the initial Sobol design it optimizes
log expected improvement on negative integrated squared error.

Call `trial = run.ask()`, evaluate `trial.params`, then call
`run.tell(trial, curve, cost=2.0, source_ref="sensor/0")`. The scalar Study
history ranks trials by negative error. Retrieve raw responses with
`run.measurement(trial.number)`. Cost, source references and named constraint
residuals are logged only and do not affect ranking or acquisition.

For service integration, `descriptor()` returns versioned JSON metadata
including bounds, trial records, grid digest, basis rank and measurement
keys. HTTP transport belongs to the external service. Save to a new directory
with `run.save(path)`. The manifest records environment and SHA-256 for
`curves.pt`, which contains target, transform, responses and optional fitted
parameters. Use `FunctionalStudy.load(path)` only with trusted snapshots.
Checksums detect corruption and do not authenticate the producer.

A history snapshot preserves pending work. Complete that trial before asking
again. Call `run.fit()` before saving to retain a trained posterior. Each
successful tell invalidates that fit. Reload tests compare scores, posterior
moments, fixed-seed QMC draws and next settings in the same environment.

## Phase 17 — visual diagnostics and synthetic experiments

Run from the root of an installed checkout. The gallery uses Matplotlib.
The public plotting helpers also accept Plotly. See the
[visualization guide](../../docs/guide/visualization.md) for channel selection,
physical units, observation masks, joint draws and pointwise intervals.

```bash
python examples/functional_visualization.py
python benchmarks/functional/campaign.py --output campaign.json
python benchmarks/functional/report.py campaign.json --nodes 33 --output comparison.png
```

The [recorded results](../../benchmarks/functional/results.json) also work
as report input. Each summary metric stores mean, median and sample SD
in that order. Records include individual seeds, elapsed seconds and,
for sequential searches, selected indices or measurement actions. Elapsed
times include setup and scoring. Runs shared the CPU with other tasks.
Peak RSS of 984.3 MiB covers the whole campaign process. Use the separate
scaling measurements below for model-specific memory comparisons.

### Paired protocol

The 720 runs cover 24 method and task combinations at 33, 65 and 129
nodes with seeds 0–9. All returned finite metrics. The runner records
exceptions and exits unsuccessfully after writing partial evidence.
Torch used one CPU thread and float64. The JSON contains package versions.
These are synthetic experiments with no equipment or material validation.

Each seed uses scrambled Sobol settings with 12 common initial designs.
Prediction tasks use 64 held-out designs. BO searches a separate pool of
64 candidates without replacement. AL has both a pool and a disjoint
64-design test set. The additional budget is 20 full evaluations or
equivalent cost. Metrics use trapezoids on the normalized domain, except
coverage, which counts individual nodes. Coverage refers to marginal
95% Gaussian intervals. FPCA uses training observations only.

* Analytic inputs combine integrated squared amplitude, gradient energy
  and a local response around level one. Labels use 4097 nodes. Grid
  drift compares predictions with a refit on every other node.
* Thermal lag uses three piecewise linear input controls and a first-order
  response with zero initial state. The coordinate baseline conditions a
  separable RBF on the Cartesian grid. Vibration uses load-dependent peaks
  over 0–100 Hz with a misspecified single-resonance reference.
* Peak inversion compares scalar lower confidence bounds with 64-draw
  expected improvement for independent nodes or five FPCA coefficients.
  Firing minimizes negative scaled mean Arrhenius rate over 60 minutes.
  Known limits are 1180 K, 10 K/min and normalized mean energy 0.75.
  The initial design can violate these limits. Subsequent points are filtered.
* Pareto objectives are integrated loss and normalized energy. Feasibility
  requires maximum absolute deviation at most 0.85. Both policies penalize
  predicted violations. The hypervolume policy uses optimistic plug-in
  values and a minimization reference of (1, 1). Violation rates include
  the initial designs.
* The acquisition comparisons use fixed RBF conditioning with length
  0.35 and diagonal regularization 1e-5. These are small reference policies,
  not timings for native qLogEI or qNEHVI. The analytic, paired and vibration
  experiments fit library models with an 18-iteration optimizer cap.
* AL uses a finite-feature Gaussian prior and exact noisy updates with
  node SD from 0.02 to 0.08. Global variance reduction integrates over
  reference settings without reading their responses. Partial measurements
  allow every fourth node with one of four offsets, or the full curve.
  Cost is the observed fraction plus 0.05 capped at one. Unspent fractions
  remain when no action fits. Action pairs identify pool index and mask
  (zero for full and one through four for the offsets).
* Fidelity compares 20 fine curves with 10 fine and 40 coarse curves at
  quarter cost. Interpolation pools both sources. The joint predictor adds
  a fine residual GP to the cheap emulator. Regret evaluates the predicted
  best test setting against the best true fine response on that test set.

### Observed tradeoffs

Mean results over ten seeds at 33 nodes follow. No superiority threshold
was used. Check the other resolutions before using these rankings.

| Case | Metric | Result |
|---|---|---|
| Analytic | RMSE | Flat 0.235, basis and functional kernel 0.184. Coverage fell from 94.1% to 78.6%. |
| Thermal | Integrated RMSE | Linear below 1e-12, coefficient 0.00422, coordinate 0.0969. The simulator is linear. |
| Vibration | Integrated RMSE | Physics 0.112, residual 0.00877, basis 0.0122. Basis had lower peak error at 0.117 Hz versus 0.200 Hz for residual. |
| Inversion | Best loss | All three reached 0.000828. Earlier gains did not persist at the final budget. |
| Firing | Feasible minimum | Sobol −1.655, control and profile GP −1.682. |
| Pareto | Feasible hypervolume | Scalarization 0.929, hypervolume policy 0.957. Violations rose from 6.56% to 17.81%. |
| AL | Integrated MSE | Random 1.85e-5, local 2.04e-5, global 1.91e-5, partial 1.96e-5. Differences were small compared with seed variability. |
| Fidelity | Fine RMSE | Fine 0.00842, interpolation 0.0822, joint 0.0144. At 129 nodes the joint error dropped to 0.00638 against 0.00842 for fine only. |

### Scaling replay

The ninth case uses the deterministic Phase 15 signal with seed 17.
Run each setting in a fresh process with the example above. There are
three representative sizes per method. Dimensions vary together, so this
experiment cannot isolate the effect of changing rank or batch size alone.

Run `python benchmarks/functional/scaling.py --output scaling.json` to
reproduce the [12 measurements and preflight decisions](../../benchmarks/functional/scaling-results.json).
Ten configurations finished. The 256 MiB single-matrix preflight rejected
exact coordinate fits at 128 × 65 and 512 × 129 before allocation
(553,779,200 and 34,898,706,432 bytes respectively). Rank is ignored
by exact and variational models.

The initial variational run at 512 × 129 × 3 violated the positive noise
prior during Adam updates at both 0.03 and 0.003 learning rates. The
reported variational series uses `--positive-noise` at all sizes with
the original 0.03 learning rate. This option preserves the initial noise
and enforces a 1e-4 lower bound via softplus. It is local to the example.
General variational model defaults are unchanged.

| 512 × 129 × 3, q=4 | Fit s | Predict s | Peak MiB | Integrated RMSE |
|---|---:|---:|---:|---:|
| Independent coefficients, rank 8 | 28.78 | 0.792 | 668.6 | 0.000128 |
| Structured coefficients, rank 8 | 546.97 | 21.156 | 1938.8 | 0.003251 |
| Variational coordinates | 39.59 | 0.089 | 407.3 | 0.026939 |

The independent basis fit was fastest and most accurate on this smooth
low-rank signal. Variational prediction used less memory and returned
marginals faster. The trial does not establish general model rankings.

## Phase 18 — acceptance review

Main at 175d7f190f3aa15bded02e0070e30bf63e00737d contains phases 01–17
([baseline CI](https://github.com/tanakakao/robotorchan/actions/runs/52408578253)).
The final phase adds the [theory chapter](../../docs/theory/37_functional_gp.md),
[implementation guide and executable index](../../docs/guide/37_functional_gp.md)
and the following audit. Count 18/18 on the feature branch only after its
required CI checks pass. A passing branch does not imply a merge or release.

### Core contracts and reuse

The 15 groups frozen in the acceptance ledger have representative runtime
tests. The following map uses file stems under `tests/functional/` unless
a path is specified. It counts groups, not individual method combinations.

| Phase | Contract | Test evidence |
|---|---|---|
| 02 | Sampling grids, masks, units, interpolation | test_functional_data |
| 03 | Fixed and fitted bases and reconstruction | test_functional_basis |
| 04 | Geometry, gradients and kernel composition | test_functional_kernel |
| 05 | Functional predictors, mixed settings | test_functional_input_gp |
| 06 | Partial, dense and structured output paths | test_functional_output_gp |
| 07 | Paired grids and frozen transforms | test_function_to_function_gp |
| 08 | Joint sampling, conditioning and noise | test_functional_uncertainty |
| 09 | Curve utility, bands, peaks and gradients | tests/objectives/test_curve_objective.py |
| 10 | Improvement and profile proposals | test_functional_bo |
| 11 | Partial and full AL, costs, pending | test_functional_al |
| 12 | Feasibility, chance and Pareto updates | test_functional_constraints |
| 13 | Causal splits, integral sensor and physics | test_functional_physics |
| 14 | Cost and fidelity decisions | test_functional_multifidelity |
| 15 | Approximation, shape and memory checks | test_functional_scaling |
| 16 | Discovery, configuration, Study and reload | test_functional_workflow |

The Phase 01 smoke case lives in `tests/examples/test_functional_curve.py`.
Phase 17 has `test_functional_reporting` plus the measured results above.
Native reuse includes GP fitting, BoTorch sampling and log improvement,
optimization, scalar Study records and the two plotting backends. Adapters
pack observations, decode posteriors, translate profile constraints and
save measurement state. Functional geometry, curve objectives, partial
variance reduction and finite-decision curve knowledge gradient supply the
domain-specific calculations. No new library runtime dependency or public
model class was introduced in the final phase.

**Configuration.** Nine canonical contracts have schemas and construction
checks. Six factory IDs are listed under Phase 16. The other three are
`kernel/FunctionalKernel`, `objective/CurveObjective` and
`functional_study/FunctionalStudy`. The latter uses the dedicated scientific
entry point. The four builder aliases are excluded. FunctionalData and
FunctionalBasis are runtime references. CurveMultiObjective, the notebook
grid adapter and the profile optimizer are direct Python composition in
these examples. The 9/9 count does not cover arbitrary exported callables.

### Six planned routes

| Representation | Decision and solver | q | Evidence and limits |
|---|---|---:|---|
| Weighted PCA | Prediction and joint draws | 2 | 106, held-out settings, no fantasies |
| Weighted PCA | qLogEI via optimize_acqf | 1 | 108, continuous box, complete curves |
| Coordinate | qLogNEI via optimize_acqf | 2 | 108, known training noise, fixed-grid latent adapter, explicit baseline |
| Profile | LogEI via optimize_profile_acqf | 1 | 109, bounds, slopes, area and fixed endpoints |
| Decoded multi-output | qLogNEHVI via optimize_acqf | 2 | 111, output constraint and separate joint risk screen |
| Partial coordinate | Global IVR over enumerated pairs | 2 | 110, analytic conditioning, single-reading update and direct Schur test in test_functional_al |

All six examples execute. Five use existing interfaces directly. The
coordinate qLogNEI route needs the notebook-local BoTorch Model adapter.
The bare scalar coordinate GP cannot supply complete curves to the
improvement factory. The q=2 AL case scores pairs without sampled fantasies.
Separate basis and coordinate fantasy tests in test_functional_uncertainty
do not certify arbitrary structured models. Likewise the constrained
qLogNEHVI example uses posterior samples, not a continuous safety guarantee.

### Reproduction

Run `python examples/run_notebooks.py` for the default suite, or repeat
`--only` with the filenames in the guide. All ten notebooks are in the
default CI shards. Outputs stay out of version control. The local run
executed each notebook in a fresh IPython process using the Agg backend
because this sandbox disallowed Jupyter socket binding. Timings below cover
all code cells including imports, excluding interpreter startup. Seed 17,
CPU double, one Torch thread, Python 3.12, IPython 9.19.1, Matplotlib 3.10.8,
Torch 2.8.0+cpu, BoTorch 0.18.1, GPyTorch 1.15.2 and linear_operator 0.6.2.

| Notebook | Code cells | Seconds | Check |
|---|---:|---:|---|
| 104 | 4 | 3.90 | Gram metric and kernel parity |
| 105 | 4 | 3.19 | Held-out quality and pool proposal |
| 106 | 4 | 3.25 | Joint draws and partial observation prediction |
| 107 | 4 | 4.06 | Analytic and sampled variance of area difference |
| 108 | 4 | 4.30 | Three updates and noisy two-design proposal |
| 109 | 3 | 4.81 | Physical ramp limits after decoding |
| 110 | 4 | 4.33 | Partial queries and conditional variance |
| 111 | 4 | 5.02 | Forecast split, two-objective proposal and band risk |
| 112 | 4 | 4.82 | Fidelity decision, chunk equivalence and variational fit |
| 113 | 4 | 4.12 | Restored posterior and next proposal |

The final local regression selection covered tests/functional, tests/docs,
tests/visualization, import boundaries, repository layout, the initial
curve example, output reduction, reduced fit and curve objective tests.
All 348 tests and 577 subtests passed. Notebook schema validation covered
154 files. The local runner checked 39 code cells across the ten new files.

**Benchmark replay.** Run `python benchmarks/functional/campaign.py --grids 33 --output replay.json`.
All 240 records (24 methods across eight tasks, ten seeds) completed.
For each group, every non-timing metric mean agreed with the Phase 17
snapshot within 1e-7 absolute tolerance. The separate ninth case used
`python examples/functional_scaling.py basis --n 32 --m 33 --c 1 --rank 2 --q 1`.
Integrated RMSE was 0.01485409, peak RSS 374.13 MiB. This is a representative
replay. The larger configurations, negative results and memory limits are
reported under Phase 17. These measurements concern synthetic signals.
