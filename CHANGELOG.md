# Changelog

robotorchanの主な変更を記録します。

形式は [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) を参考にし、
リリース番号は [Semantic Versioning](https://semver.org/) に従います。

## [Unreleased]

### Added

- Generate conditional predicted Pareto fronts from raw-space bounds, fixed features,
  categorical or continuous groups, grid/Sobol sampling, and input/output filters.
  Add two-objective line and observed step display options.

- Overlay candidate posterior means, optional marginal Gaussian error bars, and
  independently computed predicted Pareto fronts through the existing
  `plot_pareto_front` and `prepare_pareto_front_data` APIs.

- Multi-output visualization through existing posterior, slice, sample, surface and
  uncertainty plotting APIs: ordered output selection, named panels, shared-axis
  overlays for line plots, and pairwise full-dimensional Pareto projections.

- Study inspection via `fit()`, `model` and `acquisition` for completed scalar trials,
  plus Study-aware visualization with named dimensions, grouped posterior and acquisition
  slices, search diagnostics, fidelity comparisons and jointly observed Pareto/hypervolume.
  Existing explicit model and data inputs remain supported.
- `robotorchan.inverse` for direct and GP-assisted Bayesian inversion, sequential updates,
  simulation design and likelihood-free inference. Optional `inverse-sampling` and
  `inverse-sbi` extras supply Pyro, ArviZ Stats and neural SBI.
  See the [calibration migration guide](docs/guide/38_inverse_problems.md) and
  [notebooks 114–116](examples/README.md#逆問題ベイズ逆解析sbi).
- Public library metadata and OSS project files.
- Model, theory, and executable Notebook documentation coverage for the current public model API.
- Optional `tree` extra for scikit-learn-backed surrogates.
- Installed-wheel smoke tests across Linux and Windows with Python 3.11–3.13.

### Changed

- **Breaking:** `Study.optimize(n_trials=..., q=...)` now counts model-based
  BO iterations, excluding initialization. Use `max_evaluations=...` for a
  per-call cap on new evaluation attempts (including initial and failed
  evaluations). Initialization fills only the missing completed observations;
  `n_initial_trials=0` supports warm starts with existing observations.

### Fixed

- Bound PyTorch to `<2.16` while the current BoTorch / linear_operator stack
  requires `torch.jit.script`; align CI and installation instructions.

## [0.1.0] - Unreleased

Initial public release (release date to be set when `v0.1.0` is published).

### Added

- BoTorch-first surrogate models for regression, binary classification, and active learning.
- Acquisition optimization, mixed-variable and q-batch candidate selection, and constraint handling.
- TuRBO, cost-aware / multi-fidelity, safe, preference, transfer, and combinatorial BO workflows.
- Known-DAG Causal BO with hard interventions, per-set GPs, LogEI, ask/tell, and benchmarks.
- Decoupled BO and active learning with evaluation masks, partial observations and costs.
- Contextual and temporal GP modeling, forecasting, dynamic BO and temporal active learning.
- Physics-informed GP components, residual learning, physical constraints, calibration and data assimilation.
- Capability-aware component selection, typed mixed-variable Study and representative application examples.
- Bayesian experimental design acquisitions for information gain, Gaussian A/D/E/c/G/I criteria, goal-oriented design, model discrimination, EVSI, and robust or sequential design.
- Uncertainty propagation and risk estimation, local/global sensitivity analysis, and UQ-oriented active learning.
- Optional Matplotlib/Plotly visualization of posteriors, acquisitions, candidates, histories and specialized workflows, including automatic input-space slices.
- NGBoost regression surrogate and portable configuration descriptors for supported components.
- Japanese guides, theory documentation, and executable notebooks.
- Python distribution packaging and GitHub Actions validation for wheel and sdist.

The final release date will be recorded when `v0.1.0` is published.

Until `v0.1.0` exists, the Unreleased section intentionally has no compare link that assumes the
tag has already been created.

[0.1.0]: https://github.com/tanakakao/robotorchan/releases/tag/v0.1.0
