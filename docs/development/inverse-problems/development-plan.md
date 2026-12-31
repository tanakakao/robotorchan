# Bayesian inverse problems development plan

Phases 1–19 have merged. See the [completion ledger](implementation-status.md) for the final audit and limitations.
Target: robotorchan core, BoTorch-first. Baseline main: 38859349f97fd1b92a72d06f73d33146b2d07a01.

## Scope and priorities

Infer unknown parameters or functions from observations, with calibrated posterior uncertainty.
Prioritize GP-assisted Bayesian inference and active simulation selection. Classical inference
is a baseline and reusable foundation, not a competing probabilistic programming framework.
Neural SBI is optional integration. Reliability, REST endpoints and MPC are outside scope.

Read [architecture](architecture.md), [research survey](research-survey.md),
[numerical contracts](numerical-contracts.md), [benchmarks](benchmark-plan.md) and
[status](implementation-status.md). Follow repository contribution and internal contracts.
Use one coherent PR per phase unless a documented technical reason requires otherwise.

## Phases

### Phase 1: Audit and prototype

Inventory calibration, functional, temporal, UQ, experimental design and public APIs; inspect upstream versions and licenses. Reproduce linear Gaussian posterior with existing calibration and document gaps. No duplicate implementation.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 2: Problem contracts

Define parameter space, observations, forward callable and result contracts; validate batch/event shapes, bounds, dtype, device, masks and simulator failures.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 3: Priors and likelihoods

Reuse torch distributions and Gaussian calibration; add only missing observation models, correlated noise and transforms with Jacobians. Test normalized likelihoods.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 4: Deterministic and MAP

Reuse fit_calibration_map and Laplace; compare multistart least squares and constrained MAP on analytic and nonlinear cases.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 5: Sampling

Reuse sample_calibration_mcmc; optional Pyro HMC/NUTS adapter; test diagnostics, transforms and reproducibility against exact posterior.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 6: SMC and VI

Audit existing VI; add tempered SMC only if justified, ESS-based tempering, resampling and rejuvenation; validate evidence only if supported.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 7: GP forward surrogate

Accept native BoTorch Model and callable; compare direct inference and surrogate mean baseline; retain joint output covariance.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 8: Uncertainty-aware inference

Marginalize GP uncertainty in likelihood; separate observation, discrepancy and emulator uncertainty; compare plug-in and integrated likelihood.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 9: Active inverse inference

Implement posterior-targeted acquisition with documented approximation; use optimize_acqf where compatible; compare random, Sobol and variance sampling at equal budgets.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 10: Likelihood-free inference

ABC rejection and optional sequential ABC or synthetic likelihood; distinguish simulator randomness, summary loss and tolerance bias.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 11: Neural SBI adapters

Optional sbi integration for SNPE/SNLE/SNRE where supported; no neural training framework duplication; validate prior and simulator contracts.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 12: Functional inverse problems

Reuse functional data, coordinate_posterior and curve_covariance; irregular grids, masks and joint covariance; compare pointwise baseline.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 13: Physics-informed inversion

Reuse PhysicalParameter, GaussianCalibration, discrepancy and simulator adapters; test confounding and physical constraints.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 14: Dynamic inverse problems

Reuse temporal and state-space APIs; joint trajectory likelihood and initial-state uncertainty; avoid claiming independent observations.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 15: Multi-fidelity inversion

Reuse existing fidelity models and cost semantics; target high-fidelity posterior and compare equal-cost baselines.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 16: High-dimensional identifiability

Reuse calibration_identifiability and sensitivity; low-rank or basis parameterizations; test rank deficiency and multimodality.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 17: Sequential inference and design

Reuse Bayesian experimental design; posterior update, expected information gain and experiment cost; avoid double counting observations.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 18: Discovery and workflow

Register only supported components in Stage 0 public configuration/discovery; validate compatibility, provenance and optional dependencies; no unsupported Study claims.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 19: Visualization and benchmarks

Posterior marginals, pair plots, predictive checks, diagnostics and benchmark artifacts using existing visualization and CI conventions.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

### Phase 20: Documentation and final audit

Numbered notebooks, theory/implementation guides, public exports, migration notes, reproducibility, full regression CI and completion ledger.

Exit: implementation or evidence-backed reuse decision, focused tests, documented limitations, updated status and reviewable PR. No phase is complete solely because an API exists.

## Global gates

Phase 1 must produce a symbol-level reuse matrix and executable prototype before finalizing
module names. Every later phase must report actual commands, seeds, numerical results,
CI status, changed files and unresolved failures. Do not mark unrun tests as passing.
Keep backward compatibility and avoid private BoTorch APIs and monkey patches.
Fix formatting failures and continue within the same PR when feasible.
No automatic merging. Final release readiness requires full regression checks and benchmark
evidence, including negative results. Do not promise universal superiority.
