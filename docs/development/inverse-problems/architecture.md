# Architecture and reuse boundaries

## Initial inventory (main 38859349f97fd1b92a72d06f73d33146b2d07a01)

| Existing module | Observed symbols or responsibility | Proposed action |
| --- | --- | --- |
| physics/calibration.py | GaussianCalibration, fit_calibration_map, calibration_laplace | Reuse |
| physics/calibration.py | sample_calibration_mcmc, fit_calibration_variational | Reuse before adding samplers |
| physics/calibration.py | calibration_identifiability, calibration_split_rhat, calibration_predictive_moments | Reuse and audit diagnostics |
| physics/calibration.py | calibration_prior_sensitivity, calibration_posterior_sensitivity, sample_calibration_prediction | Reuse |
| physics/parameters.py | PhysicalParameter | Reuse transforms where suitable |
| physics/discrepancy.py | Existing discrepancy module | Inspect semantics |
| functional | FunctionalData, coordinate_posterior, curve_covariance, make_functional_output_gp | Reuse |
| uq, sensitivity, uncertainty | Existing UQ modules | Audit public contracts |
| acquisition, temporal, workflow, configuration, discovery | Existing integration surfaces | Audit before registration |

This is a source inventory, not a runtime compatibility claim. Phase 1 must inspect
signatures, tests, docs, exports, existing experimental design and transitive dependencies.

## Proposed boundaries

A small inverse namespace may own problem/result contracts, inference orchestration,
surrogate likelihoods, active inference and optional adapters. Exact names are provisional.
Do not move existing calibration APIs merely for naming consistency. Prefer composition,
thin wrappers and public exports; keep existing imports valid. Forward models accept
callables or BoTorch models through explicit adapters. Do not require a GP for classical
inference. Use torch tensors and distributions by default; optional backends imported lazily.
Expose fit/infer semantics appropriate to the task rather than forcing GP fit semantics
on posterior samplers. Separate simulator, observation operator, likelihood, inference
algorithm, acquisition and diagnostics. Persist only safe, explicit data/configuration;
never deserialize untrusted executable objects. No new mandatory heavy dependencies
without an evidence-backed decision. Reuse existing CI and notebook manifests.
