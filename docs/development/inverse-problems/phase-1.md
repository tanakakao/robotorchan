# Phase 1 — linear inverse prototype and reuse audit

Audited main `7d746d225b98e49787e0ea265db3b541a62973b1`. Keep the public
namespaces. The executable prototype is [a regression test](../../../tests/physics/test_inverse_linear_gaussian.py).
It exercises the actual calibration object and the experimental design update together.
The existing test_linear_gaussian_calibration in test_physics_calibration.py
uses a hand-written target and a standard normal prior.

## Reuse matrix

Paths are relative to src/robotorchan. Test names below refer to tests in the
corresponding area. Rows describe source contracts unless measured below.

| Surface | Existing contract and evidence | Decision and remaining boundary |
| --- | --- | --- |
| physics.GaussianCalibration | inputs (n,d), observed (n,), mean(X,theta), discrepancy(X,Z,theta), scalar or (n,) positive variance, scalar log_prior. See [guide](../../guide/physics_calibration.md), Notebook 97 and test_physics_calibration. | Reuse log_likelihood for normalized conditional density and __call__ for unnormalized target. Full observation R can go directly to gaussian_calibration_log_likelihood. Keep measurement error separate from discrepancy because conditional_prediction propagates the latter to new points. |
| physics.fit_calibration_map, calibration_laplace | Scalar differentiable target, vector start, LBFGS with strong Wolfe search, then negative Hessian at an interior mode. | Reuse both. Check gradient separately. A proper prior can supply curvature in a data-null direction. |
| physics.sample_calibration_mcmc, fit_calibration_variational | Random walk returns chain × draw × parameter. Reparameterized diagonal Gaussian uses noisy reverse KL objective. Both accept generator. | Keep baselines. calibration_split_rhat is classical. Add rank/folded diagnostics and bulk/tail ESS before convergence claims. Diagonal VI cannot recover the off-diagonals below. |
| physics.calibration_identifiability, calibration_prior_sensitivity, calibration_posterior_sensitivity | Fixed-covariance whitened Jacobian SVD, alternative-prior modes and posterior approximations. | Reuse for local confounding and prior dependence. Rank ignores covariance derivatives and global symmetries. |
| physics.calibration_predictive_moments, sample_calibration_prediction | Combine conditional moments by total covariance or draw joint predictions per parameter draw. | Preserve dependence across outputs. Avoid adding measurement noise to already noisy predictions. |
| physics.PhysicalParameter, physics/discrepancy.py | value_from_raw and raw_log_prior handle constrained coordinates and Jacobian. AffinePhysicalLaw and ModulatedResidualKernel compose physical trends and residual structure (test_discrepancy). | Reuse transforms once in raw-space sampling. State coordinates for MAP. Keep kernel parameters distinct from physical parameters. A residual GP can absorb a physical trend. |
| functional.FunctionalData, make_functional_output_gp | True mask identifies observed entries, per-value noise. [Functional guide](../../guide/37_functional_gp.md). | Reuse representation. Phase 12 must apply one index order to observations, predicted means and both covariance axes, and specify quadrature weights. |
| functional.coordinate_posterior, curve_covariance | Scalar coordinate GP at X and grid gives latent [...,q,k], candidate-major joint [...,qk,qk], optional residual and observation terms and byte cap (test_functional_uncertainty). | Reuse full covariance. Combine independent R + K once. Require cross terms for dependent errors. |
| temporal.LinearStateSpace, kalman_filter, kalman_smoother | Filter returns joint log_likelihood via innovations, supports irregular times and NaN gaps, stationary default or initial_state (test_state_space). | Reuse for centered linear Gaussian trajectories. multivariate_kalman_filter and bootstrap_particle_filter merit separate validation. A particle log estimate needs pseudo-marginal safeguards. |
| acquisition.active_learning.parameter_design.gaussian_parameter_posterior_covariance, gaussian_parameter_information_gain | Sensitivity, parameter covariance and joint observation covariance determine update and entropy reduction without outcomes (test_parameter_design). | Reuse module functions directly. Updating the mean still needs data. Never update twice on one batch. |
| acquisition.make_calibration_information_gain, make_particle_calibration_information_gain | Gaussian linearization with frozen conditional covariance, or weighted joint draws with base samples (test_particle_information). Both accept pending points. | Reuse for new physical experiments. Emulator queries instead reduce uncertainty about the posterior at fixed observed data. Keep costs and variables separate. |
| uq.propagate_uncertainty, sensitivity.posterior_sobol_indices | Callable or Model with input draws/distributions, optional weights and model uncertainty. Sobol path draws use a Model and joint point cap (tests/uq/test_propagation and test_posterior_sensitivity). | Reuse forward propagation on posterior draws. GP path uncertainty differs from parameter uncertainty. Avoid independent-input Sobol interpretations for correlated posteriors. |
| uncertainty.CorrelatedGaussianPerturbation, EmpiricalScenarios | Input scenarios around robust BO candidates. | Keep perturbations distinct from priors over fixed unknowns. |
| configuration.build_component, discovery.describe_component, workflow.ProblemSpec | Analysis already configures fit_calibration_map. Acquisition references include gaussian_calibration and multivariate_normal (test_configuration_scientific). | Defer new registration to Phase 18. Keep references explicit and preserve Study semantics. |

Phase 2 should test finite values, simulator failure, mask, batch/event and dtype/device
contracts around the existing callables before choosing any new namespace. In Phase 7
use public BoTorch Model.posterior with observation_noise=False for latent predictions.
A callable remains sufficient for the direct baseline.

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
