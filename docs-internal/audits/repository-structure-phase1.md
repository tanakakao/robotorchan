# Repository architecture and structural consolidation — Phase 1

Audit date: 2026-12-17 JST. Baseline main commit:
`f6394c9223b54aa900d05a5b35d6eb24e46a5950`.

## Scope and evidence

The complete, non-truncated Git tree was retrieved from GitHub. All 2,575
tracked file paths and their blob identifiers were inventoried. Counts are
tracked files, not functions, algorithms, or executed tests. Selected design
contracts, package entry points, state-space, assimilation, online-update and
existing architecture tests were read. The local checkout was unavailable
because github.com could not be resolved. No full source AST scan, reference
graph, runtime import, wheel build, notebook execution or numerical suite
was run locally. Those checks remain gates, not completed evidence.

The earlier [API and architecture audit](quality-phase1-api-architecture.md)
and its follow-up work own API usability, dispatch, capability resolution
and cross-feature quality. Do not restart that work under this plan. Open
CI restructuring and case-study PRs also retain their own ownership.

## Inventory

| Root | Tracked files |
| --- | ---: |
| src | 566 |
| tests | 946 |
| benchmarks | 444 |
| docs | 291 |
| examples | 163 |
| docs-internal | 78 |
| .github | 60 |
| scripts | 20 |
| root files | 7 |
| Total | 2575 |

There are 240 tracked directories. The source contains 565 Python files
and one typing marker; tests contain 946 Python files.

| Source package | Python files | Direct Python files | Corresponding test Python files |
| --- | ---: | ---: | ---: |
| acquisition | 34 | 23 | 104 |
| benchmarks | 139 | 139 | 173 |
| causal | 13 | 13 | 11 |
| models | 170 | 7 | 252 |
| objectives | 2 | 2 | 15 |
| optim | 87 | 26 | 127 |
| physics | 39 | 39 | 47 |
| reduction | 5 | 5 | 6 |
| semantics | 11 | 11 | 16 |
| study | 7 | 7 | 18 |
| temporal | 48 | 48 | 73 |
| uncertainty | 2 | 2 | 1 |
| workflow | 7 | 7 | 12 |

Counts include initializers. The root initializer is the remaining source
Python file. Test counts are not evidence of coverage. All 13 top-level
functional packages have a corresponding test directory.

### Exact duplicate blobs

There are two groups of identical file contents across the baseline.

- The multiclass and multiclass/standard initializers have the same
  docstring only. Both own their package boundary; keep them.
- Five outcomes.csv files under
  benchmarks/cross_library/results/surrogates/scaling/ (d18, n192, n48,
  noise030, reference) share a blob. Keep until the experiment manifests,
  configurations, run provenance and consumers have been compared.

No other exact source blob duplicates were found. Near-duplicate code,
dead code, or equivalent implementations cannot be ruled out by hashes.

## Ownership decisions

Use the existing [architecture](../architecture/architecture.md),
[temporal contract](../architecture/temporal-extension.md),
[physics contract](../architecture/physics-informed-extension.md) and
[documentation contract](../maintenance/documentation-structure-contract.md).
The root layout is retained. Keep existing public package exports and
documented import routes. An internal module move is not automatically
a public API break, but must be classified before execution.

| ID | Scope | Decision | Phase |
| --- | --- | --- | --- |
| S01 | Root and top-level packages | Keep; no new root package | 2 |
| S02 | models, optim, acquisition | Keep established families; inspect only outliers | 2 |
| S03 | physics | Candidate grouping; inspect dependency and public ownership first | 2 |
| S04 | temporal and models/temporal | Keep distinction; candidate grouping of forecast and data utilities | 2 |
| S05 | Numerical primitives | Compare state-space discretization and covariance checks | 3 |
| S06 | Generic GP update versus temporal/physics adapters | Compare contracts, not names | 3 |
| S07 | Benchmark modules | High-priority responsibility grouping and wheel scope audit | 4 |
| S08 | Exact duplicate result files | Retain until provenance/consumer review | 4 |
| S09 | Tests, docs, examples, scripts | Keep root roles; synchronize only affected assets | 5 |
| S10 | Dependency and public API gates | Reuse existing contracts; extend coverage where needed | 1, 6 |
| S11 | Unused or legacy code | No confirmed deletion candidates; require reference and behavior evidence | 2–5 |

All candidates are conditional; no production move, deletion or numerical
change is approved by file count alone.

### S03–S04: physics and temporal

Physics has 39 direct modules, temporal has 48 and models/temporal has 22
Python files in total. Candidate groups for physics are physical
components/kernels/operators, calibration, equations, dynamics and
assimilation. Candidate groups for temporal are time-axis/data preparation,
forecast and validation, classification adapters, and state inference.
Choose the smallest stable grouping after reviewing imports, exports and
test ownership. Do not create singleton or speculative packages.

The temporal contract deliberately distinguishes low-level time utilities
from actual BoTorch model implementations. Preserve it. Physics composes
existing GP mean/covariance interfaces; no physics-only Study, Factory
or optimizer is needed. Keep standard GP composition usable independently
of temporal or physical functionality.

### S05–S06: common functionality candidates

Observed source:
- `temporal/state_space.py`: stationary Matérn state model with a
  stationary-covariance subtraction and a small-step Van Loan branch.
- `physics/state_space.py`: nonstationary linear dynamics with explicit
  initial moments and scaled/composed Van Loan discretization.
- `models/temporal/state_space.py`: BoTorch model consuming temporal
  state-space and Kalman primitives.
- `physics/assimilation.py`: vector nonlinear EKF returning the existing
  `KalmanResult` imported from the temporal Kalman module. This is
  demonstrated existing reuse, not a duplicate filtering API.
- `temporal/online.py`: data retention and forgetting;
  `models/temporal/online.py`: conditioning and variational update;
  `physics/online_discrepancy.py`: predict-then-condition residual GP.

State model types must remain distinct. Only consider extracting a narrow
discretization primitive after float32/float64, tiny and long interval,
stability, covariance and autograd checks. Preserve stationary subtraction
and explicit nonstationary semantics. For online updates, distinguish
native BoTorch model acceptance, raw-data provenance, fixed observation
noise, missingness, chronological prediction and hyperparameter refitting.
Do not combine adapters merely because they use conditioning.

### S07: benchmarks

All 139 installable benchmark Python files are direct children. Filename
groups include 25 empirical_, 24 comparative_, 10 physical_, 8 temporal_,
and 5 decoupled_ modules (the latter excludes decoupled.py). These are
navigation candidates, not proof of shared implementation. Prioritize
comparative, empirical, and domain-specific suites; keep common problems,
metrics, registry, runner and result contracts discoverable. Reporting,
problem definitions and shared utilities may cross groups.

The wheel currently includes src/robotorchan. Repository benchmarks
already own experiment execution and retained artifacts. Before moving
anything out of the wheel, inventory user-facing exports and references,
determine which experiment helpers are reusable versus repository-only,
and preserve reproducibility and documented imports. Compare actual wheel
contents in Phase 5; do not infer bloat from file count alone.

## Existing validation and Phase 1 change

The existing [import-boundary tests](../../tests/test_import_boundaries.py)
parse implementation modules with AST and check cycles and direct owner
imports. Initializer bodies are excluded from that graph; dynamic imports
and actual runtime initialization need separate verification. The existing
[public namespace tests](../../tests/test_public_namespace_contracts.py)
and [repository layout tests](../../tests/test_repository_layout.py)
provide additional guards. The namespace tests now explicitly cover
causal, physics, temporal, models.temporal, semantics and study exports
without a parallel test framework. Runtime results are pending CI.

## Bounded implementation roadmap

1. Phase 1: baseline tree, duplicate findings, existing contract review,
   prioritized ownership decisions and namespace guard coverage.
2. Phase 2: inspect physics, temporal, acquisition, models and optim
   ownership; move only coherent groups with all references updated.
3. Phase 3: compare specific shared primitives; merge only proven
   equivalent logic with numerical and behavioral regression tests.
4. Phase 4: group benchmarks by responsibility and check reusable versus
   repository-only code, retained artifacts and provenance.
5. Phase 5: synchronize tests, notebooks, docs, scripts, CI and packaging
   for actual changes. Coordinate with existing workstreams.
6. Phase 6: execute existing import, namespace and layout guards,
   full relevant test suites, documentation checks and representative
   notebook/benchmark and packaging checks. Record remaining justified
   exceptions and stop when the gates are met.

For each move, record old/new path, owning module, public import impact,
tests and references. For each merge or deletion, require content and
consumer evidence plus preserved behavior. No new feature, mandatory
dependency, broad compatibility facade, or unconditional hierarchy
expansion is part of this plan. Preserve existing documented imports;
if a genuinely public path would be removed, stop for explicit approval
or a deliberate compatibility policy. Keep PRs coherent by feature group.

## Phase 1 status

Static tree and exact-duplicate audit complete; representative ownership
review complete; full source graph execution and semantic duplicate
analysis remain pending. No production code was changed. CI confirmation
is required before Phase 1 is accepted. This is a scoped structural
baseline, not a certification of all 565 source files or numerical results.

## Phase 2 implementation checkpoint (2026-12-18 JST)

The five focused PRs have passed their individual CI and documentation
checks; the acquisition PR also passed notebook schema validation.

| PR | Ownership decision | Moved modules |
| --- | --- | ---: |
| [#2168](https://github.com/tanakakao/robotorchan/pull/2168) | Temporal classification | 8 |
| [#2169](https://github.com/tanakakao/robotorchan/pull/2169) | Physical equation learning and data assimilation | 7 |
| [#2170](https://github.com/tanakakao/robotorchan/pull/2170) | Continuous forecast extensions | 4 |
| [#2171](https://github.com/tanakakao/robotorchan/pull/2171) | Safe optimization | 4 |
| [#2172](https://github.com/tanakakao/robotorchan/pull/2172) | Temporal acquisition criteria | 7 |

No further directory moves are selected for Phase 2. The established model
families, optimizer backends and strategies, generic acquisition composition,
causal, reduction, semantics, uncertainty, objectives, study and workflow
retain their ownership. Remaining temporal/physical primitives are retained
rather than introducing small speculative packages. Benchmark ownership is
reserved for Phase 4. This is a scoped structural decision, not an assertion
that all source implementations have been semantically audited.

All five PRs were still open at the checkpoint. Merge #2168 before #2170,
and retarget #2170 to main if needed. #2171 and #2172 overlap in three files;
recheck their mergeability and rerun CI after integration. Phase 2 remains
conditionally accepted pending merged-main validation. The first Phase 3
change touches no files changed in the five Phase 2 PRs.

## Phase 3 initial implementation

Extract the shared Van Loan block exponential into the existing low-level
temporal state-space module. Retain the separate transition exponential and
stationary covariance subtraction in the stationary GP path, and the scaled
composition, validation and finite-moment check in physical dynamics.
No new dependency, package, public class or API is introduced. Regression
coverage compares both paths with analytic scalar Ornstein–Uhlenbeck
moments, including zero, tiny and long intervals in float32 and float64,
and checks gradients and unstable nonstationary dynamics. CI is pending.

## Phase 3 scoped implementation checkpoint (2026-12-18 JST)

At main `dcb57ef5d22eaa463656ee97ba7357cb515601e8`, the merged Phase 2
classification, physics, safety and acquisition groups were confirmed in
the tree. PR #2170 had been merged into its feature-branch base rather
than main; [#2174](https://github.com/tanakakao/robotorchan/pull/2174)
replays its previously validated forecasting changes onto main.

The Phase 3 implementation scope is complete, subject to integration:

| PR | Shared implementation | Retained distinct contracts |
| --- | --- | --- |
| [#2173](https://github.com/tanakakao/robotorchan/pull/2173) | Van Loan block exponential | Stationary GP versus general physical dynamics |
| [#2175](https://github.com/tanakakao/robotorchan/pull/2175) | Assimilation tensor checks | EKF, ensemble and variational covariance contracts |
| [#2176](https://github.com/tanakakao/robotorchan/pull/2176) | Robust utility aggregation and safe candidate pools | Scenario transforms, safety scoring, seeded draw precision |
| [#2177](https://github.com/tanakakao/robotorchan/pull/2177) | Native transfer optimizer dispatch and greedy fantasies | TAF acquisition, RGPE ranking, joint acquisition construction |

All five PRs (#2173–#2177) had individually passed CI and documentation
checks before this documentation update. Their changed-file sets are
pairwise disjoint (37 reported changed files, with renames counted once).
All were open and individually mergeable at the checkpoint. This does
not establish integrated runtime behavior.

### Deliberately retained implementations

- Physical state-space and extended Kalman validation share a short
  symmetry/PSD predicate with the same scale-relative tolerance. Retain
  it for now rather than create a new cross-component numerical layer
  or couple the two algorithms solely for this predicate.
- Ensemble covariance square roots, constrained Gaussian covariance repair,
  Laplace precision checks, and joint posterior entropy have different
  definiteness, tolerance, factorization or batch contracts. They are
  not interchangeable merely because they use eigenvalues or Cholesky.
- Actual-observation GP conditioning, physical residual predict-then-update,
  replay SVGP training, raw-space reduced GP adapters and transfer
  posterior-mean fantasies have different inputs, provenance or update
  semantics. Preserve native BoTorch conditioning and the existing owners;
  only the identical TAF/RGPE proposal loop was consolidated.
- Do not add a parallel Factory, Study, optimizer backend, common numerical
  package, or forwarding API merely to reduce the number of similar lines.

### Integration gate and next phase

Reuse the existing static import-boundary tests, public namespace contracts,
repository layout contracts, numerical regressions, notebook checks,
and packaging CI. The static graph excludes aggregator bodies and cannot
prove runtime dynamic imports; retain runtime factory and import checks.
No extra test framework is warranted. The five PRs must be merged into
main and the resulting main CI must pass before Phase 2 and Phase 3
are fully accepted. The documentation update also requires its own CI.
No full-source semantic duplicate scan or local full-runtime suite is
claimed. Phase 4 owns benchmark grouping and reusable-versus-experiment
boundaries; it is not part of this closeout.


## Phase 4 scoped implementation checkpoint (2026-12-18 JST)

The five benchmark grouping PRs have individually passed CI and documentation
checks. Their integration into main remains pending.

| PR | Benchmark owner | Moved modules |
| --- | --- | ---: |
| [#2178](https://github.com/tanakakao/robotorchan/pull/2178) | Physics | 10 |
| [#2179](https://github.com/tanakakao/robotorchan/pull/2179) | Temporal, including scalability | 9 |
| [#2180](https://github.com/tanakakao/robotorchan/pull/2180) | Decoupled | 6 |
| [#2181](https://github.com/tanakakao/robotorchan/pull/2181) | Comparative | 24 |
| [#2182](https://github.com/tanakakao/robotorchan/pull/2182) | Empirical | 25 |

### Shared benchmark ownership

Representative source review covers problem, runner, metrics, extended_metrics,
registry, config, storage, persistence, checkpoint, comparison, reporting,
profiling, execution_profiles, random_streams, strategy_rng and candidate_view.
Retain these shared modules at the benchmark root. Problem and registry define
the common problem contract; configuration and runner consume it; metrics
consume trajectories; comparison and reporting summarize them. Candidate views
isolate oracle information, and RNG utilities isolate reproducible streams.
These are cross-family dependencies, not comparative or empirical owners.

Storage, persistence and checkpoint have distinct versioned JSON contracts:
complete configured experiments, individual trajectories and resumable prefixes
with RNG state. They already share selected decoding helpers. Do not merge
their schemas or validation simply to reduce file count. Keep existing public
exports and common problem families. No additional production move is selected
from this representative review.

### Integration and packaging gate

The wheel configuration packages src/robotorchan, not repository-level
experiment scripts and retained results. This is a configuration review,
not an inspection of a newly built wheel. Preserve stored result data and
schemas. Verify actual wheel contents and imports, existing layout and
dependency tests, and benchmark smoke tests after integration. Check dynamic
imports, mock targets, CLI module names and documentation links as well as
ordinary imports. Individual CI success is not integrated-main validation.

Merge #2181 before #2182 and retarget #2182 to main before merging it.
Recheck all five PRs for conflicts and run integrated CI. Phase 4 remains
conditionally complete in implementation scope only; final acceptance
requires merged-main validation. No full semantic duplicate scan or local
runtime execution is claimed.


## Phase 6 integrated structural review (2026-12-18 JST)

Baseline main: `c0ef756947a76fee7f81b6f6350201ce575ee6c9`. All seven Phase 5 PRs
(#2184–#2190) are merged. The tree contains 578 source Python files and
948 test Python files; counts are descriptive, not quality targets.
The five benchmark families contain 74 non-initializer modules in total.
The documentation workflow on this baseline passed; integrated CI was pending
at review time. Final acceptance requires successful CI on this closeout PR
and the merged main, including distribution and installed-module checks.

Phase 5 synchronized specialist tests, notebook navigation, binary GP evidence
scripts, engineering documents and distribution validation. Phase 6 extends the
existing layout guard for specialist test ownership and evidence scripts and
records stable ownership rules in the architecture document. No new production
API, workflow or dependency is introduced. Searches for obsolete dotted benchmark
module prefixes returned no indexed matches; this is not an exhaustive text scan.
Historical references remain evidence of earlier states, not current import routes.
No claim is made of exhaustive semantic deduplication, all optional execution
paths, or independently rerun retained scientific results. Keep distinct result
artifacts until their provenance and consumers justify consolidation.
