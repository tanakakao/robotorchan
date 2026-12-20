# Bayesian experimental design completion audit

Audit baseline: e482ac356a401399f4068dc0a785abd29c30d032. Evidence: [CI run 50598781641](https://github.com/tanakakao/robotorchan/actions/runs/50598781641).

| Area | Assessment |
| --- | --- |
| Gaussian optimal design | Existing D criterion retained; A/E/c/G/I share posterior covariance machinery |
| General EIG | NMC/PCE share joint observation contract |
| Variational EIG | BA/VNMC/ACE share observation integration; external proposal training |
| Goal and decision design | Shared finite-posterior likelihood integration |
| Sequential design | Finite Bayes update; two-stage EVSI reuses finite-posterior integration |
| Cost and robustness | Acquisition wrappers and existing risk measures |
| Simulation | Gaussian callback adapter; existing calibration model reused |
| Public API | Eight added acquisition classes exported at both acquisition levels and registered |
| Factory and optimizer | Existing create_acquisition and optimize_acqf; integration regressions |
| Documentation | Theory and guide; Notebook 35 sections 18–26 |
| Benchmark | 36 information and 14 decision records retained with provenance |

## Boundaries and overlap decisions

Keep Gaussian particle EIG as a specialized vectorized path alongside general likelihood
goal-oriented EIG. Keep Gaussian local sensitivity design distinct from predictive GP
EPIG and functional variance reduction: their targets and statistical assumptions differ.
The Gaussian and general posterior update helpers have distinct signatures; no breaking
API consolidation is introduced in this phase. Simulator helpers remain module-local
public APIs, not acquisition registry entries. No new optimizer, Study or registry
framework is introduced. External posterior updates and proposal training remain caller-owned.

## Remaining research and validation

No claim of full external digital twin integration, likelihood-free inference,
arbitrary-horizon policy learning, automatic Study posterior inference, or general
distributionally robust optimization. The benchmarks are small synthetic fixtures;
real-world and broader nonlinear comparisons, including comparative variational
estimator performance, remain follow-up research. Notebook schema success is distinct
from individual notebook execution. This audit covers the BED modules, registry,
public exports, corresponding tests and documentation, not every repository subsystem.

See [guide](09_active_learning.md), [theory](../../theory/acquisition/09_active_learning.md),
and [benchmark documentation](../../../benchmarks/README.md).
