# Changelog

robotorchanの主な変更を記録します。

形式は [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) を参考にし、
リリース番号は [Semantic Versioning](https://semver.org/) に従います。

## [Unreleased]

### Added

- Public library metadata and OSS project files.
- Model, theory, and executable Notebook documentation coverage for the current public model API.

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
- Japanese guides, theory documentation, and executable notebooks.
- Python distribution packaging and GitHub Actions validation for wheel and sdist.

The final release date will be recorded when `v0.1.0` is published.

Until `v0.1.0` exists, the Unreleased section intentionally has no compare link that assumes the
tag has already been created.

[0.1.0]: https://github.com/tanakakao/robotorchan/releases/tag/v0.1.0
