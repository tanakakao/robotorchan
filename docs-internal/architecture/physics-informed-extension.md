# Physics-informed extension: design and roadmap

Status: Phases 1 through 14 merged into main; Phase 15 integrated validation started.
Audited main commit: e01de9725cda3b0f08cdc79914608f48d85562f5.

## Existing interfaces and reuse (Phase 1 baseline)

| Existing source | Observed contract | Decision |
| --- | --- | --- |
| models/standard/single_task.py | SingleTaskGP forwards mean_module, covar_module, input_transform, outcome_transform | Compose physical mean and residual kernel; no duplicate GP |
| models/standard/variational.py | SingleTaskVariationalGP forwards mean and kernel; fit uses stored training data | Reuse; validate transformed training path before claiming transform compatibility |
| models/standard/single_task.py | MixedSingleTaskGP exposes cont_kernel_factory but not mean_module | Evaluate upstream support before extending; do not silently ignore physical mean |
| models/standard/multi_fidelity.py | SingleTaskMultiFidelityGP accepts covar_module | Reuse fidelity coordinates and cost-aware acquisition; add discrepancy only where needed |
| models/base.py | fit, make_mll, raw data retention | Preserve existing contracts |
| temporal/state_space.py, temporal/kalman.py | LinearStateSpace, discretize, kalman_filter, kalman_smoother | Reuse linear dynamics and filtering |
| temporal/particle_filter.py, temporal/online.py | Modules present; detailed behavior not yet verified | Inspect at Phase 11 |
| acquisition/composition.py | Objective and feasibility bridges | Reuse acquisition composition |
| models/factory.py, acquisition/factory.py, optim/factory.py | Existing registries | Extend existing registry only if a distinct public model or acquisition is warranted |
| study/study.py | ask, tell, ask_batch, optimize, available observations | No parallel physics Study |

BoTorch dependency is >=0.18.1,<0.19; Python >=3.11. Keep the existing core dependency set. Optional symbolic or numerical inference backends must be checked for licensing, Python 3.11–3.13, Windows and CPU support before adding extras. No optional backend is approved by this phase.

## Design contracts

- Physical functions consume physical coordinates and return physical units. A mean used inside a GP must instead return model-space values. For affine normalization x=(u-a)/b and standardization z=(y-m)/s, use m_GP(x)=(g(a+b*x)-m)/s. Never apply either transform twice. Start with fixed affine transforms and single-output semantics; reject unsupported combinations explicitly.
- Residual model f=g+delta: a deterministic g is a mean function; uncertain g requires joint uncertainty or a justified independence assumption. Multiplicative and nonlinear correction may require non-Gaussian posterior handling.
- Preserve batch, q, output shapes, dtype/device, autograd and state serialization. Fixed tensor constants should be registered buffers; learned parameters must be registered parameters with appropriate constraints.
- Non-differentiable simulators must not be presented as differentiable acquisition objectives; choose existing compatible search strategies or fit a surrogate.
- Linear operators act on both covariance arguments, cov(Lu,L'u)=L_x L'_x' k. Check kernel differentiability, covariance symmetry and positive semidefiniteness. Distinguish hard structural constraints, virtual observations and soft likelihoods; finite collocation does not guarantee global satisfaction.
- Calibration separates observation noise, parameter uncertainty and structural discrepancy. Report identifiability limitations; no claim of unique parameter recovery.
- Existing fit/posterior contracts take precedence. Test condition_on_observations and fantasize where supported, and reject unsupported lookahead. Register capabilities only after executable evidence.
- Keep components in physics/ as needed, specialized models in models/physics/ only when composition fails, acquisitions in acquisition/. No physics-specific Factory, Study or optimizer. Do not create empty package trees.

Current implementation ownership: equation identification, coefficient calibration,
trajectory identification and external equation import live under `physics/equation_learning/`.
Data assimilation implementations live under `physics/data_assimilation/`. General symbolic
expressions, calibration, local differential operators and state-space primitives retain their
existing owners. The canonical user imports remain available from `robotorchan.physics`.

## Roadmap and acceptance

| Phase | Scope | Acceptance evidence |
| --- | --- | --- |
| 1 | Audit, contracts, smoke tests | Existing exact/variational mean-kernel composition and exact GP acquisition gradient |
| 2 | Physical means, parameters, features, simulator adapter, coordinate bridge | Unit and transform tests, serialization, fit/posterior |
| 3 | Additive, multiplicative, affine and input-dependent discrepancy | Compare physical-only, GP-only and hybrid; uncertainty semantics |
| 4 | Symmetry, invariance, physical kernels | PSD, symmetry and gradient tests |
| 5 | Derivative observations | Mixed value/derivative analytic checks |
| 6 | Linear operators, representative ODE/PDE, boundary and shape constraints | Analytic residual and constraint tests; distinguish exact/approximate |
| 7 | Bayesian calibration and inverse problems | MAP, approximate/posterior inference and identifiability diagnostics |
| 8 | Physics multi-fidelity | Fidelity bias, cost and target-fidelity evaluation |
| 9 | Symbolic regression and equation discovery adapters | Safe expression conversion, independent validation and residual GP |
| 10 | Physics dynamics and temporal GP | Rollout, state-space and uncertainty checks |
| 11 | Data assimilation and domain adaptation | Reuse filters, test joint state/parameter updates |
| 12 | Physics-informed BO, piBO, ColaBO | Reuse standard acquisitions; compare regret and prior misspecification |
| 13 | Physics-informed AL | Information gain for parameters, models and fields; cost-aware selection |
| 14 | Optional PINN/neural operator interoperability | Explicit posterior and capability contract; no new solver framework |
| 15 | Integrated validation, benchmark and documentation | CI, public API, guide and notebook coverage |

Phase-specific implementation must include tests and documentation together. Final evaluation includes RMSE, NLPD, coverage, extrapolation, equation residual, constraint violation, parameter error, regret, evaluation cost and misspecified physics. Use matched seeds and budgets. MPC, generic PDE solvers, symbolic search engines and standalone PINN training frameworks are out of scope. External backend availability and detailed temporal compatibility remain open gates, not completed features.

## Phase 2 acceptance record

Verified PR #2132 head: 67ac1e827321ea32296b63264c8ba8f96599d4d1.
CI run 48404969981: all 21 jobs successful, including Python 3.11–3.13.
Python 3.13 core suite: 5244 passed, 19 skipped, no failures.
Documentation links run 48404969922 and Notebook schema run 48404969952 succeeded.
Default notebook job 148664599293 executed all 100 notebooks, including Notebook 92.

| Acceptance item | Implementation and evidence |
| --- | --- |
| Physical mean and fixed affine coordinates | physics/means.py, physics/coordinates.py; foundation and integration tests |
| Physical scalar parameters | physics/parameters.py; constraints, prior registration, gradient and state_dict tests |
| Features and simulator evaluation | physics/features.py, physics/simulator.py; positive reference scaling and evaluation-only contract |
| Matched transformations | make_physics_transforms; raw coordinate reconstruction and constant-output scale tests |
| Exact GP integration | Existing SingleTaskGP; fit, posterior, acquisition gradient, conditioning and fantasy tests |
| Mixed integration | Existing MixedSingleTaskGP gains optional keyword-only mean_module; existing mixed variational model reused |
| Variational integration | Existing fit applies fitted transforms before minibatching; raw data and transform statistics retained |
| Documentation and examples | Physics foundation Theory and Guide, Notebook 92 including Arrhenius example |

Acceptance scope: scalar output, fixed affine coordinate mappings, unbatched transform
construction, differentiable torch physical mean and evaluation-only external simulators.
The exact GP conditioning/fantasy evidence is for the tested single-output configuration;
no blanket claim about every model or lookahead acquisition is made. Mixed physical means
accept numeric category encodings, but automatic categorical-column transform construction
is not included. Rebuild matched transforms when training statistics change. General
nonlinear transforms, multi-output physics means, uncertainty in physical laws,
Bayesian parameter posteriors and discrepancy alternatives are outside this foundation.
No physics-specific GP class, Factory, Study, acquisition optimizer or dependency was added.

Phase 3 may build additive, multiplicative, affine and input-dependent discrepancy
components on this foundation. It must distinguish deterministic corrections from
stochastic physical predictions and report uncertainty assumptions and comparative
evidence; it must not assume all corrections preserve Gaussianity.

## Phase 3 acceptance record

Verified PR #2133 head: 1d0e7b284af2ddc81824d3ffda08fafa96c4fd4e.
CI run 48461576222: all 22 jobs successful, including Python 3.11–3.13.
Python 3.13 core suite: 5258 passed, 19 skipped, no failures.
Documentation links run 48461576223 and Notebook schema run 48461576191 succeeded.
Default notebook job 148862985431 executed all 101 notebooks, including Notebook 93.
Physics discrepancy job 148862985270 verified all 90 expected records.

| Acceptance item | Implementation and evidence |
| --- | --- |
| Additive discrepancy | Reuse PhysicsMean with a residual kernel |
| Affine and input-dependent deterministic correction | AffinePhysicalLaw with scalar, PhysicalParameter or callable coefficients |
| Multiplicative discrepancy | ModulatedResidualKernel; analytic covariance, diagonal, PSD and gradient tests |
| Independent stochastic physical prediction | PhysicalCovarianceKernel plus ordinary residual kernel; output-scale and covariance tests |
| Correlated Gaussian components | SharedLatentResidualKernel; positive and negative cross-covariance, conditioning and fantasy tests |
| Non-Gaussian product prediction | independent_product_moments and multiply_correction_samples; analytic and Monte Carlo checks |
| Product observation learning | product_expected_log_likelihood; mean-field variational objective with two existing latent GPs, loss reduction and fitted sampling tests |
| Existing model integration | Exact, native mixed mean, mixed covariance composition, transformed variational GP, acquisition gradient and state_dict tests |
| Comparative evaluation | Five methods, three physical misspecification scenarios, three seeds, interpolation/extrapolation |
| Documentation | Discrepancy Theory and Guide, executed Notebook 93 |

The first validated pilot (run 48453440339) is archived as summary.csv and manifest.json
under benchmarks/surrogates/results/physics_discrepancy/. The manifest identifies
the original revision, job and artifact containing raw and paired records. The subsequent
CI reran the same benchmark and verified its record completeness. This small synthetic
pilot found standard GP had the lowest mean extrapolation RMSE in all three scenarios.
Multiplicative correction had lower interpolation RMSE in the accurate and wrong-trend
scenarios, but only 35.4% extrapolation coverage in the wrong-trend scenario. These results
are not evidence of general superiority and motivate calibration, model uncertainty,
and misspecification-aware decision making in later phases.

Acceptance boundaries: deterministic scalar physical means and weights; supplied PSD
physical covariance; structured shared-latent Gaussian dependence; independent-product
moments and paired sample composition; independent mean-field latent variational
distributions with a known positive Gaussian observation variance. The last case has a
non-Gaussian latent response, not a non-Gaussian observation noise model. It exposes an
objective component and an executable learning example, not a new automatic fit or
BoTorch Model/Posteriors wrapper. General dependent product inference, component
identifiability, arbitrary cross-covariance, automatic non-Gaussian BO/AL and lookahead
are not established. Native mixed GP covariance replacement and all variational or
multi-output combinations are not implied by the tested cases. Dense modulated covariance
has quadratic matrix storage. No new dependency, physics-specific GP, Factory, Study
or optimizer is introduced.

Phase 4 starts from existing kernel composition and coordinate contracts. It should
cover physical feature maps, invariance and symmetry, representative nonstationary,
Green-function and vector-field constructions where mathematically justified. Reuse
existing kernels where possible; validate PSD, symmetry, gradients and physical
coordinate semantics before extending model capabilities.

## Phase 4 acceptance record

Verified PR #2134 head: 9b62245f9ddf2c3819d73894d4a3f28f60618c20.
CI run 48505559829: all 23 jobs successful, including Python 3.11–3.13.
Python 3.13 core suite: 5279 passed, 19 skipped, no failures.
Documentation links run 48505559683 and Notebook schema run 48505560161 succeeded.
Default notebook job 149010422592 executed all 102 notebooks, including Notebook 94.
Physics kernel job 149010422430 verified 48 evaluation records.

| Acceptance item | Implementation and evidence |
| --- | --- |
| Physical feature covariance | PhysicalFeatureKernel with dimensionless features, fixed affine coordinates, gradient and diagonal tests |
| Finite scalar symmetry | FiniteGroupInvariantKernel; group closure, independent argument invariance, PSD, exact GP and acquisition tests |
| Continuous orthogonal scalar symmetry | RadialInvariantKernel; arbitrary-angle invariance and transformed variational GP |
| Continuous radial vector symmetry | RadialEquivariantKernel; component covariance, equivariant posterior and invalid component tests |
| Finite vector symmetry | FiniteGroupEquivariantKernel; orthogonal representations, multiplication validation, nonradial variance, posterior and serialization |
| Nonstationary covariance | PhysicalGibbsKernel and PhysicalAnisotropicKernel; stationary and isotropic limits, batched covariance, PSD, gradients |
| Green response | GreenFunctionKernel and unit-interval Dirichlet Poisson response; quadrature covariance, boundary and posterior tests |
| Differential constraints | CurlFreeRBFKernel and DivergenceFreeRBFKernel; PSD, derivative identities, exact GP and posterior gradients |
| Native workflow | Existing create_model, Study ask/tell, qLogEI, conditioning and fantasy for tested reflection-invariant scalar exact GP |
| Documentation | Physics kernel Theory, Guide, executed Notebook 94 |

The reflection-symmetry pilot is archived under benchmarks/surrogates/results/physics_kernels/
with all 48 raw records, 96 summary rows, 48 paired differences, and a provenance manifest.
At eight observations, correct symmetry reduced mean reflected-side RMSE from 0.630060
to 0.044322 (93.0%); latent 95% coverage was 100% versus 97.9%.
With false symmetry, the same comparison gave RMSE 1.161183 versus 0.752044 but coverage
40.0% versus 2.5%. Imposed symmetry residual was numerically zero in both scenarios.
Thus structural constraints can improve extrapolation while creating overconfidence
when misspecified. This is a small synthetic pilot, not a benchmark of every kernel
or general superiority. Four- and eight-point budgets are not a guaranteed nested sequence.

Acceptance boundaries: fixed affine physical coordinates; finite orthogonal group
projection and exact radial continuous symmetry, not arbitrary Lie groups; independent
latent components for finite equivariance; scalar or positive-definite local Gaussian
lengthscale matrices; fixed quadrature of correlated forcing, not a general PDE solver;
isotropic analytic RBF curl/divergence-free vector covariance in Euclidean space.
Mean functions must obey the same structural constraints; use common output units
for vector components and exclude discrete component indices from normalization and
continuous optimization. Finite quadrature does not guarantee exact continuous forcing
equations; boundary preservation is specific to the response and mean. Dense matrices,
quadratic group averaging and pairwise Cholesky costs limit scalability. No universal
multi-output posterior wrapper, arbitrary continuous equivariance, native mixed
kernel integration, or blanket fantasy support is claimed. Factory/Study evidence
is for the tested scalar configuration. No new dependencies, GP classes, Factory,
Study or optimizer were introduced.

Phase 5 should reuse the coordinate contracts and analytic differential covariance
experience. Start by auditing native derivative kernels and their output ordering,
then implement mixed function/partial-derivative observations only where needed.
Validate chain-rule scaling, joint covariance blocks, missing observations,
PSD, fit/posterior and prediction/decision compatibility before claiming support.


## Phase 5 acceptance record

Verified PR #2135 head: 32b7361fa3d405cdb506b41e03451d1d2d6b0914.
CI run 48717715852: all 24 jobs successful, including Python 3.11–3.13.
Python 3.13 core suite: 5312 passed, 19 skipped, no failures.
Documentation links run 48717715761 and Notebook schema run 48717715775 succeeded.
Default notebook job 149756236914 executed Notebook 95 successfully.
Physics derivative job 149756236549 verified all 252 expected records.

| Acceptance item | Implementation and evidence |
| --- | --- |
| Native first partial covariance | DerivativeObservationKernel selects RBFKernelGrad and Matern52KernelGrad rows; analytic, batch, PSD and gradient tests |
| Missing observations and known noise | Indexed rows; omit missing rows; explicit per-row variance in exact GP |
| Physical units | derivative_targets and fixed affine chain rule; no transform of observation metadata |
| First and second directional covariance | DirectionalDerivativeRBFKernel; all nine order pairs checked against automatic differentiation |
| Mixed second derivatives | Two physical directions; extended rows; analytic covariance, PSD and posterior Hessian checks |
| Gray-box derivative mean | DifferentialPhysicsMean reuses PhysicsMean; parameter gradients, no_grad prediction and physical scaling |
| Variational inference | Existing SingleTaskVariationalGP with fixed value inducing points and minibatch ELBO; first-order tests and second-order pilot |
| Native decisions | Existing create_model, create_optimizer, qLogEI and qPosteriorVariance with fixed observation metadata; value-only Study history plus fixed auxiliary sensitivities |
| Conditioning and fantasy | Tested single-output exact GP with known row noise and partial derivative observations |
| Documentation | Derivative Theory, Guide, executed Notebook 95 |
| Comparative evaluation | Seven methods, two budgets, three noise/bias scenarios and three seeds; 252 records |

The validated pilot summary and provenance manifest are archived under
benchmarks/surrogates/results/physics_derivatives/. Raw and paired records,
dependency snapshot and revision remain in the referenced CI artifact; they
are not copied into the repository. At base budget eight, accurate sensitivity
data improved mean extrapolation RMSE relative to the 24-row value-only GP
from 0.253468 to 0.040086 (second-order) and 0.027044 (with physical mean).
Latent 95% coverage increased from 62.5% to 100% for both. With systematic
derivative bias, the corresponding coverages collapsed to 1.25% and 0%,
and interpolation RMSE was 0.093577 and 0.093313 versus 0.014388 for the
24-row value-only control. The tested SVGP achieved 0.244143 interpolation
RMSE and 0.045691 extrapolation RMSE in the accurate scenario, with 100%
coverage; this is not evidence of well-calibrated or superior sparse inference.
Its common learned noise differs from the exact GP's known row-specific noise.
Small-problem fit times are not a scalability benchmark. Equal scalar
observation counts do not imply equal experimental costs. No general
superiority or closed-loop BO/AL performance claim follows from this pilot.

Acceptance boundaries: scalar latent Gaussian responses and fixed affine
coordinates; first partials for RBF and Matern 5/2, arbitrary first and
bilinear second directional observations for RBF only. All rows of a GP
must have the same encoding width, and metadata are not continuous decision
variables. Physical means must be differentiable and row-independent;
inference_mode, multiplicative and stochastic physical derivative models,
higher-than-second derivative observations and arbitrary kernel differentiation
are not established. Fixed inducing points with common Gaussian noise are
supported in the tested cases; learnable spatial-only inducing points and
heteroscedastic variational likelihoods are not implemented. Study evidence
is limited to maximizing function values with fixed auxiliary sensitivity
data; no automatic derivative-history management, asynchronous pending,
or cross-observation information-gain acquisition is claimed. Dense covariance
costs remain; the native first-partial selector materializes complete blocks.
No new dependency, GP class, Factory, Study or optimizer was introduced.

Phase 6 should reuse these differential covariance and coordinate contracts
for general linear operators, representative ODE/PDE and boundary observations.
Distinguish exact structural constraints from finite virtual observations and
soft approximations. Do not interpret this acceptance as a general PDE solver.

## Phase 6 implementation scope

Start with finite linear observations of one scalar latent field, composed
from the existing differential kernel and mean. Each row represents one
weighted sum, possibly across distinct points, with its own noise variance.
Use fixed term counts and explicit zero-weight padding. Do not split one
measured residual into independent synthetic observations. Operator
coefficients are supplied in physical units with a common response scale.
A zero mean or correctly transformed operator mean is required. Subsequent
work covers representative PDE and boundary helpers, quadrature and
conservation, shape constraints and uncertainty semantics. Distinguish
soft finite observations from globally exact constraints.

## Phase 6 acceptance record

Verified PR #2138 head: cde0484ce6be72bffd9244959e11413e10f4a470.
CI run 48914898656: all 25 jobs successful, including Python 3.11–3.13.
Python 3.13 core suite: 5333 passed, 19 skipped, no failures.
Documentation links run 48914898646 and Notebook schema run 48914898663 succeeded.
Default notebook job 150439303838 executed all 104 notebooks, including Notebook 96.
Physics operator job 150439302974 verified all 90 expected records.

| Acceptance item | Implementation and evidence |
| --- | --- |
| Linear operator covariance and mean | Finite weighted differential rows; explicit matrix contraction, PSD, diagonal, rectangular, batch and gradient tests |
| Local ODE/PDE and boundaries | Local value/gradient/Hessian coefficients, mixed derivatives, physical scaling, Robin and mixed boundary tests; Poisson analytic example |
| Nonlocal observations and balances | Physical quadrature weights, directional flux, padding, signed combinations and integral conditioning tests |
| Soft shape knowledge | One-sided marginal probabilities, exact single-event moments and sequential ADF; joint value/gradient/curvature tests |
| Finite hard constraints | Exact Gaussian equality conditioning and independent truncated Gaussian rejection samples; analytic and Monte Carlo tests |
| Nonlinear approximation | Local scalar linearization and Taylor remainder test; no global nonlinear solver |
| Variational shape learning | Probit expected log likelihood and full-data mixed Gaussian/sign ELBO with existing variational GP and fixed inducing rows |
| Native decision workflow | Existing create_model, create_optimizer, qLogEI, qPosteriorVariance, Study ask/tell, conditioning and fantasy tests |
| Numerical stability | Explicit spectral-budget covariance repair; rejects material indefiniteness and asymmetry; correction recorded |
| Comparative evaluation | Five methods, two budgets, three scenarios, three seeds; 90 raw records and 240 summary rows |
| Documentation | Operator Theory and Guide, executed Notebook 96 |

The verified pilot summary and provenance are archived under
benchmarks/surrogates/results/physics_operators/. Raw and paired records,
revision and environment remain in the original CI artifact.
At base budget eight, correct equation observations reduced mean latent RMSE
from 0.070917 for the 16-value control to 0.019617; adding soft shape knowledge
gave 0.018724. True-equation residual RMSE changed from 1.846606 to 0.043965
and 0.043956 respectively. Latent 95% coverage was 75.6%, 100%, and 100%.
With wrong curvature, equation-only RMSE was 0.157501 and coverage 19.5%;
the equation-plus-shape approximation gave 0.156762 and 20.3%.
The imposed monotonicity violation rate was zero in both wrong-curvature
cases despite degraded predictions. For nonmonotone truth, the correct
equation-plus-shape method retained a 26.8% negative mean-derivative rate;
soft signs do not enforce hard feasibility. The maximum group-mean spectral
covariance correction was 2.6226e-12 in covariance units.
This is a small one-dimensional pilot, not general PDE, cost-equivalent,
closed-loop decision, or posterior calibration evidence.

Acceptance boundaries: scalar latent field, finite linear combinations of
value and first/second directional observations with RBF differential
covariance, fixed affine coordinates and known deterministic physical
coefficients. Local Hessian coefficients are non-divergence form. General
coupled PDEs, nonlinear PDE solvers, unknown coefficient inference, automatic
mesh construction and exact continuous-domain constraints are not established.
Quadrature is finite; noise and discretization errors must be distinguished.
ADF is order-dependent, approximate and not a truncated distribution.
Rejection sampling requires positive definite covariance and sufficient
acceptance probability; exact equalities may yield singular covariance.
The explicit repair budget is a numerical safeguard, not constraint noise.
Mixed variational training is a full-data example, not automatic mixed
likelihood fit or minibatch scaling. The tested BO/AL/Study workflow uses
Gaussian operator observations; arbitrary non-Gaussian posterior integration,
cross-observation information gain and global hard shape-constrained decisions
are not established. No new GP class, dependency, Factory, Study or optimizer
was introduced. Finite dense operator covariance and repeated term evaluation
limit scaling.

Phase 7 may now proceed after merge, reusing physical parameters, means,
discrepancy components and finite observation operators. Separate calibration
parameter uncertainty, measurement noise and structural discrepancy, and test
identifiability and posterior predictive uncertainty. Do not treat the finite
constraint implementation as a general inverse-problem solver.

## Reading baseline

- Rasmussen and Williams, Gaussian Processes for Machine Learning (2006), chapters 2, 4 and 9: mean/covariance, derivatives.
- Kennedy and O'Hagan (2001), Bayesian Calibration of Computer Models, DOI 10.1111/1467-9868.00294.
- Solak et al. (2003), Derivative observations in Gaussian process models of dynamic systems.
- Álvarez, Luengo and Lawrence (2009), Latent Force Models.
- Brunton, Proctor and Kutz (2016), Discovering governing equations from data by sparse identification of nonlinear dynamical systems, DOI 10.1073/pnas.1517384113.

These are foundational reading candidates; method-level literature verification is required before implementing each phase. This design does not assert that all proposed methods are currently supported.


## Phase 7 acceptance

The calibration core and its tests, Notebook 97, and the paired 96-record
linear Gaussian pilot passed all 26 CI jobs at revision
`1a48e6cb6c8811899caa81690a4d8e50d105fc48`
([run 49000438427](https://github.com/tanakakao/robotorchan/actions/runs/49000438427)).
The public API covers Gaussian likelihood, MAP, Laplace, random-walk
Metropolis, diagonal VI, joint physical/discrepancy parameter inference,
local mean sensitivity, prior sensitivity, predictive mixture moments and
sampling. PhysicalParameter transformations are functional and include
raw-coordinate prior Jacobians. Numerical prediction jitter is explicit.

The acceptance scope is scalar Gaussian calibration with caller-provided
differentiable callbacks for gradient-based methods, and dense covariance.
The benchmark uses known covariance hyperparameters and a linear physical
model; it does not validate general nonlinear or joint hyperparameter recovery.
Local identifiability, prior sensitivity and joint discrepancy gradients
are covered by focused tests, not a separate multi-seed campaign.
Classical split R-hat is a diagnostic, not convergence certification.
HMC/NUTS, full covariance VI, generic non-Gaussian likelihoods, and a
BoTorch model representing the complete calibration mixture are outside
this acceptance scope. The native BO/AL integration tests use a plug-in
physical mean and do not propagate full parameter uncertainty into acquisition.

See the [calibration guide](../../docs/guide/physics_calibration.md),
[theory](../../docs/theory/physics_calibration.md),
[Notebook 97](../../examples/notebooks/97_physics_calibration.ipynb) and
[benchmark summary](../../benchmarks/surrogates/results/physics_calibration/summary.csv).
Phase 7 is eligible for merge after final documentation-only changes pass CI.
Phase 8 should reuse existing multi-fidelity GP and acquisition interfaces
rather than create a parallel calibration-specific optimization framework.


## Phase 8 acceptance record

Verified implementation and archive revision in PR #2140:
`01d72b3bf885586b7bf37f3f9d69dffd0e0c659c`.
[CI run 49066193172](https://github.com/tanakakao/robotorchan/actions/runs/49066193172)
passed all 27 jobs. Python 3.13 core suite: 5363 passed, 19 skipped.
Documentation links run 49066193142 and notebook schema run 49066193180 passed.
Default notebook job 150930285826 executed Notebook 98; benchmark job
150930285749 reran the multi-fidelity pilot successfully.

| Acceptance item | Implementation and evidence |
| --- | --- |
| Physical mean integration | Native continuous and mixed multi-fidelity GP mean_module extension; existing defaults retained |
| Fidelity bias | FidelityBias with deterministic target-vanishing term and explicit physical coordinate |
| Hierarchical Gaussian residual | autoregressive_fidelity_kernel with independent innovation covariance, scalar and input-dependent deterministic transfer; analytic PSD, batch, diagonal and gradient tests |
| Nonlinear transfer | NonlinearFidelityPredictor with joint pathwise uncertainty propagation through independently fitted scalar Gaussian stages |
| Sample-based decision model | NonlinearFidelityModel with empirical EnsemblePosterior, fixed common random numbers, q-batch and qEI gradient tests |
| Bayesian calibration | Existing GaussianCalibration with hierarchical discrepancy, analytic MAP/Laplace reference and target predictive uncertainty test |
| BO and AL | Target LogEI, native MF-KG and affine cost utility, target EPIG, budgeted two-step AL and notebook refitting |
| Comparative evaluation | Equal-cost fixed allocations, six methods, three scenario labels, two budgets, three seeds; 108 records, 252 summary rows, 210 paired differences |
| Documentation | Theory, Guide, executed Notebook 98, documentation navigation and inventory |

The original successful pilot archive is under
[physics_multifidelity results](../../benchmarks/surrogates/results/physics_multifidelity/manifest.json).
Raw, summary and paired rows are committed; all aggregates were independently
recomputed from the raw rows with agreement within 1e-9. The archive revision
and its benchmark job are distinct from the full successful CI revision.
At cost 48, linear AR RMSE was 0.06265 versus 0.10495 for high-only,
while its coverage and recommendation regret were worse. Correct nonlinear
physics MF RMSE was 0.03465 versus 0.07483 for high-only, with lower coverage
and worse moment NLPD. Wrong physics MF RMSE was 0.36128 versus 0.09649 for
native MF. Nonlinear AR did not outperform high-only in this pilot.
The wrong-physics scenario reuses linear truth and observations, with only
the supplied physical prior changed. See the [benchmark analysis](../../benchmarks/README.md)
for the comparison design and limitations.

Acceptance scope: single-output physical means and explicit affine coordinate
contracts; discrete hierarchical residuals require integer fidelity codes.
The nonlinear model is an independently trained hierarchy with latent
Gaussian stage posteriors and empirical fixed-target predictions, not a
jointly trained deep GP. No Gaussian analytic or fantasy acquisition support
is claimed for that empirical posterior. Nonlinear fidelity selection,
uncertain training-input integration, general calibration-mixture acquisitions,
and adaptive equal-budget BO performance comparisons remain outside this
verified scope. The input-dependent transfer benchmark uses a fixed function,
not a learned nonlinear transfer. Fixed-allocation regret is grid
recommendation regret, not cumulative regret. New dedicated model adapter
is justified by posterior semantics; no parallel Factory, Study, optimizer
or dependency was added. Full registry integration of the new empirical
model is not asserted.

Phase 8 functional acceptance is satisfied on the verified revision.
The final analysis/acceptance documentation changes must pass CI before merge.
Phase 9 may proceed after merge, focusing on symbolic physical structure
and equation discovery without introducing chemistry-specific scope.


## Phase 9 implementation scope

Audit of main after Phase 8 found physical means, parameters, coordinate
transforms and derivative/operator observations but no symbolic-expression
adapter or SINDy implementation. Existing PhysicsMean and SingleTaskGP
provide the residual GP interface. This phase focuses on equation discovery
adapters and finite candidate-library identification, not a general symbolic
search engine or chemistry-specific descriptors.

1. Restricted differentiable scalar expression conversion with explicit
   input names and registered physical parameters; no eval or arbitrary calls.
2. Candidate-equation library and sparse identification with column scaling,
   threshold/refit, explicit regularization and support diagnostics; reuse
   PyTorch linear algebra without adding mandatory dependencies.
3. Observed derivative / externally estimated derivative equation discovery;
   time alignment, train/validation separation and independent trajectory
   or equation residual validation; no silent future-information leakage.
4. Selected expressions and coefficient uncertainty/calibration integration
   with PhysicsMean, residual GP and relevant derivative/operator contracts.
5. Symbolic model alternatives and misspecification comparisons; existing
   BO/AL interfaces for compatible differentiable residual GPs.
6. Theory, Guide, executable notebook and matched-seed benchmark with
   equation recovery, coefficient error, prediction and extrapolation,
   uncertainty and cost where applicable.

External symbolic-search packages are optional adapter candidates, subject
to license, CPU/Windows and Python version checks before any new dependency.
Do not claim global symbolic discovery or general nonlinear PDE inversion
from a fixed candidate library. Expression validity, units and domain are
separate from evidence that an equation describes the underlying physics.

Initial implementation: SymbolicPhysicalLaw uses a restricted AST grammar
(real constants, named variables/parameters, arithmetic, unary signs and
sin/cos/tanh/exp/log/sqrt/abs) and torch operations. It registers
PhysicalParameter modules, preserves batch and input derivatives, rejects
unknown syntax and nonfinite outputs, and can be passed to PhysicsMean.
The grammar and parameter mapping are constructor configuration, not
encoded by state_dict; reconstruct the same expression before loading state.
Finite output validation is not proof of differentiability at every point
or dimensional consistency. No external symbolic backend is required.

## Phase 9 acceptance evidence

The implementation includes restricted expression conversion, scaled STLSQ,
independent trajectory validation and threshold selection, trainable symbolic
physical means, existing GaussianCalibration integration and native BO/AL
workflow tests. External expressions and coefficient tables are imported as
data without a new backend dependency. Theory, Guide and Notebook 99 are
registered. CI, documentation and notebook schema checks passed at revision
058e5402e7bdac47405a2f3ac63f1b7cc7257561 before benchmark integration.

The [symbolic benchmark archive](../../benchmarks/surrogates/results/physics_symbolic/manifest.json)
contains 90 measured records from successful job 151008338241, run
49091316628, revision 407f261eaa0eb02898c805b8b9eb2b1d0c6e854d.
Summary and paired statistics were independently recomputed. At 16 target
observations, fixed residual GP RMSE was 0.017544 versus 0.082278 for standard
GP with the correct library, but 0.128706 with missing terms and 0.259923
with noisy discovery. Symbolic approaches use 32 additional discovery
observations, so this is not an equal-total-cost comparison. The oscillator
support was recovered in all three seeds per derivative scenario at 16
observations per trajectory. These are synthetic pilot results, not general
performance guarantees. See the [analysis](../../benchmarks/surrogates/results/physics_symbolic/README.md).

Acceptance boundaries: finite candidate library, autonomous nonstiff ODE,
point-estimated derivatives, fixed selected structure for calibration,
plug-in residual GP acquisitions, no external search backend execution,
no structural Bayesian averaging or full calibration-mixture acquisition.
Full CI passed at revision 1976721a179ebb33c231ac38686d59a75613ff7a:
[run 49093753805](https://github.com/tanakakao/robotorchan/actions/runs/49093753805)
passed all 28 jobs, with 5388 passed and 19 skipped in the Python 3.13
core suite. Documentation links run 49093753809 and notebook schema run
49093753815 passed. Notebook job 151015964497 executed Notebook 99
successfully, and benchmark job 151015964278 verified all 90 records again.
The original archive contains 264 summary and 126 paired rows.

Phase 9 functional acceptance is satisfied on this verified revision.
This acceptance-record-only change must pass its checks before merge.
Phase 10 may proceed after merge; no merge is asserted here.

## Phase 10 implementation scope

Reuse existing temporal forecasts, temporal and spatiotemporal kernels,
state-space representations, filtering contracts, physical parameters,
symbolic equations and residual GP models. No separate temporal Factory,
Study or GP fitting engine is planned.

1. Shared differentiable nonstiff RK4 for explicit time-dependent dynamics;
   preserve the existing autonomous symbolic rollout interface.
2. Physical trajectory mean and temporal residual GP, including irregular
   times and independent forecast origins, with explicit physical units.
3. Physics-informed autoregressive transition and derivative residual
   learning; distinguish state-level discrepancy from rate discrepancy.
4. Linear physical state-space dynamics and process uncertainty, reusing
   existing Kalman primitives where their stationary contracts apply;
   nonstationary initial distributions require explicit treatment.
5. Propagation of uncertain initial states and physical parameters with
   coherent joint trajectories; distinguish parameter, residual and process
   uncertainty. No independent resampling of static parameters per step.
6. Temporal forecasting and streaming compatibility, spatiotemporal
   residuals where appropriate, independent validation and uncertainty
   evaluation. Data assimilation algorithms belong to Phase 11.
7. Theory, Guide, notebook and paired synthetic benchmarks with correct
   and misspecified dynamics, forecast accuracy, calibration and runtime.

Initial implementation generalizes the Phase 9 RK4 implementation rather
than creating a parallel integrator. Existing physical means and joint
forecasts are exercised together. The first tests cover irregular time
steps, time-dependent forcing, differentiability and native GP posterior
sampling. The integrator is not a stiff solver, adaptive error controller
or stochastic differential equation solver. Step counts are discrete.


## Phase 10 acceptance evidence

PhysicalTrajectory, PhysicalTransition, PhysicalLinearDynamics,
physical_trajectory_forecast and physical_rate_forecast are implemented
with native GP means, existing recursive sampling and ForecastResult.
Tests cover irregular times, parameter gradients, analytic SDE moments,
paired draws, online chunk equivalence and space-time residual prediction.
Theory, Guide and Notebook 100 are registered. The notebook runner supports
numeric prefixes beyond 99. A dense linear operator preserves the
semidefinite transformed rate covariance until conditional sampling.

[Forecast pilot](../../benchmarks/surrogates/results/physics_temporal/manifest.json)
and [dynamics pilot](../../benchmarks/surrogates/results/physics_temporal_dynamics/manifest.json)
contain 75 measured records, 128 summary rows and 60 paired differences.
All archived summaries were recomputed. At 16 observations the correct
physical mean improves long-horizon RMSE versus standard GP, but physics
alone is best in this scenario. In the separate misspecified rate pilot
at 16 Euler steps, RMSE is 0.01727 with the physical rate GP, 0.01072 with
standard rate GP and 0.09465 with physics alone. Paired initial state
and parameter draws yield terminal variance 0.10284 versus analytic
0.104 and permuted-draw 0.19528. See the
[analysis](../../benchmarks/surrogates/results/physics_temporal/README.md)
for experimental limitations. No general performance guarantee is claimed.

Full CI at revision 245410cc4d8d0c0f67513a395919b52212c8c8d7 passed
all 30 jobs ([run 49120987123](https://github.com/tanakakao/robotorchan/actions/runs/49120987123)).
Documentation links run 49120987098 and notebook schema run 49120987078
also passed. Dynamics job 151102041286 and notebook job 151102041287
passed. Acceptance boundaries: deterministic nonstiff RK4 and fixed-grid
interpolation; explicit Euler for Gaussian rate trajectories; constant
linear SDE with specified initial moments; fixed-mean streaming;
state-level discrepancy draws are distinct from process noise.
General nonlinear SDE integration, adaptive or stiff solvers and
nonstationary observation assimilation are not provided in this phase.

Phase 10 functional acceptance is satisfied on the tested revision.
The archive and acceptance documentation changes must pass their checks
before merge. Phase 11 data assimilation follows merge; no merge is
asserted here.


## Phase 15 integrated validation

Baseline: main revision 2db6ec76c13e440e08abf3365510fbde65fb8f60, after merge of PR #2146.
The final phase consolidates evidence rather than adding another GP family.
The public physics namespace exposes composable physical components; the
existing model, acquisition, optimizer and Study interfaces remain the
decision layer. External empirical predictions and Gaussian moment
approximations have distinct capability contracts.

Acceptance work packages:

1. Inventory public exports, model/acquisition capabilities, documentation and
   measured benchmark provenance from all fourteen preceding phases.
2. Verify cross-phase composition: external function uncertainty with affine
   coordinates and residual GP; calibrated parameter uncertainty with
   coherent function predictions; dynamics/assimilation and decision
   interfaces where the mathematical contracts agree.
3. Verify existing Factory, Study, BO and AL routes, including conditioning,
   serialization and unsupported-operation boundaries. Do not advertise
   arbitrary combinations or register unsupported acquisitions.
4. Consolidate measured benchmarks with comparable metrics and explicit
   scenario, budget, seed and uncertainty assumptions. Do not pool incompatible
   metrics or count repeated baselines as independent experiments.
5. Consolidate Theory, Guide and executable examples, cross-links and
   capability limitations. Keep execution code in notebooks.
6. Final full CI, evidence reconciliation, public API review and release
   readiness assessment. No new dependency, solver framework or CI job
   is planned.

Initial cross-phase regression: fixed external physical ensemble moments
are transformed with the existing affine coordinates, composed with a
residual GP, and compared against direct physical-space Gaussian conditioning.
Use the same observations and physical noise in both calculations. Check
joint covariance, posterior gradients and native acquisition optimization.


### Public surface inventory and cross-phase evidence

At revision 32bc2b4f2e35edd0dfd81d1849aff92de09e0c7e, the physics package contains
38 implementation modules plus its initializer, with 104 declared public
exports and 47 physics test files (counts of files and names, not features
or individual tests). The following inventory maps the roadmap to existing
components, not new parallel APIs.

| Scope | Public components or existing routes | Focused evidence |
| --- | --- | --- |
| 1–2 foundation | PhysicsMean, PhysicalParameter, AffinePhysicsCoordinates, SimulatorAdapter | test_foundation, test_integration |
| 3–4 discrepancy and kernels | AffinePhysicalLaw, PhysicalCovarianceKernel, ModulatedResidualKernel, symmetry kernels | test_discrepancy, test_physics_kernels, test_physics_symmetry |
| 5–6 observations and constraints | DerivativeObservationKernel, LinearOperatorKernel, finite Gaussian conditioning | test_physics_derivative_workflow, test_physics_operator_workflow |
| 7–9 calibration, fidelity and discovery | GaussianCalibration, autoregressive_fidelity_kernel, SymbolicPhysicalLaw, fit_sparse_equations | test_physics_calibration_integration, test_physics_multifidelity, test_equation_discovery |
| 10–11 dynamics and assimilation | PhysicalLinearDynamics, physical_trajectory_forecast, ensemble_assimilation, physical_domain_kernel | test_physics_temporal_integration, test_ensemble_assimilation, test_domain_adaptation |
| 12–13 decisions | existing acquisition and optimizer interfaces, physics BO and AL tests | test_physics_bo, test_physics_active_learning |
| 14 external interoperability | ExternalPhysicsEnsemble and SimulatorAdapter | test_external_ensemble, test_external_pinn, test_external_operators, test_external_physics_workflow |

The cross-phase suite in
[tests/physics/test_physics_cross_phase_integration.py](../../tests/physics/test_physics_cross_phase_integration.py)
covers transformed external moments, calibration moments, assimilated
trajectories, multi-fidelity structural constraints and native decisions.
The first four integration tests passed CI run 49757297973 at revision
b717a1eef43b8be90d55a981d20345428b9d10b3. A fifth test checks state
reconstruction, sequential conditioning and fantasy predictions with
fixed hyperparameters. It passed CI run 49760042201 at revision
55e8bd9eea22aee2d141b24e337cd6431b788611. External Python callbacks
and raw training data are constructor configuration, not an independently
recoverable serialized model. The finite equality-conditioned moments in
the fourth test are not themselves the posterior consumed by BO/AL.
The assimilation test uses deterministic cubature points with population
covariance; the external ensemble uses the N-1 convention, which is tested
explicitly rather than silently equated.

The repository contains ten surrogate physics benchmark manifests and two
physics AL summary files. This is a file inventory, not a count of all
physics benchmark campaigns or independent experiments. Reconcile additional
CI-only BO, AL and assimilation evidence in the benchmark consolidation
work package. Existing foundation through temporal notebooks 92–100
provide the physics example baseline; additional decision examples are
to be reconciled against their existing notebook coverage.


### Phase 15 benchmark consolidation and documentation

The [benchmark inventory](../../benchmarks/physics_integration/manifest.json)
links 16 campaigns and 1,191 evaluation records, including repeated controls
and evaluation regions. The count is not a count of independent experiments.
The consolidated archive and analysis passed CI run 49763072393 at revision
04d5011b392c90f6bd0f3af9d150cb738a6ab149. The learning map connects existing
Theory, Guide and Notebook pages; no new standalone solver is implied.
