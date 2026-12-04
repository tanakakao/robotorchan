# Cross-library benchmark

The CPU benchmark establishes an executable CPU comparison for robotorchan, BoTorch, Ax,
Optuna, BayBE and BoFire. It also provides Random and Sobol baselines.
Comparisons use the existing benchmark problems, trajectory format and metrics.

## Repository layout

| Location | Contents |
| --- | --- |
| [Public comparison reports](../../docs/benchmarks/cross_library/README.md) | Japanese and English reports, reproduction instructions, and verification record |
| [Benchmark notebooks](../notebooks/README.md) | Executable examples and a cross-library notebook that reads archived results |
| `benchmarks/cross_library/` | Compatibility entry points and shared benchmark helpers |
| `benchmarks/cross_library/optimization/` | Optimization runner, campaign launcher, adapters and statistical analysis |
| `benchmarks/cross_library/surrogates/` | Surrogate-model comparison, probabilistic prediction, scaling runners, reports and plots |
| `benchmarks/cross_library/acquisition_optimizers/` | Acquisition-optimizer domain comparison runner, reports and plots |
| `benchmarks/cross_library/workflows/` | Public API comparison probes and examples |
| `benchmarks/cross_library/common/` | Shared surrogate and optimizer statistical summaries |
| `benchmarks/cross_library/case_studies/` | Real-data, materials, cost-aware, binary quality and process-window runners, reports and coverage inventory |
| `benchmarks/cross_library/active_learning/` | Active learning comparison runners and reports |
| `benchmarks/cross_library/advanced_bo/` | Advanced BO comparison runners and reports (TuRBO, Safe BO, multi-fidelity, transfer, combinatorial, preference/contextual, causal, decoupled, robust and lookahead) |
| Migrated runner, report and plot entry points | Backward-compatible CLI and Python import entry points |
| `benchmarks/cross_library/results/` | Archived manifests, execution records, summaries, and figures grouped by campaign |

The canonical experiment configurations are in `optimization/`, the result schema in
`common/`, and dependency locks in `requirements/`. Legacy Python entry points remain available for compatibility. Configuration, schema and lock files now use only their canonical locations. Historical manifests retain the original campaign provenance.

## Reproduce the smoke run

From the repository root on Linux x86_64, create a separate CPython 3.12 environment.

```sh
python3.12 -m venv .venv-benchmark
. .venv-benchmark/bin/activate
python -m pip install --require-hashes -r benchmarks/cross_library/requirements/requirements-linux-x86_64-py312.lock
python -m pip install --no-deps -e .
python -m pip check
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m benchmarks.cross_library.optimization.run --seeds 0 \
  --output results/cross-library-smoke.jsonl --summary results/cross-library-smoke.csv
```

Use new output paths on each run. Select cells with `--libraries` and
`--problems`, or supply a JSON array of cells with `--config`. Each cell has
`problem`, `library`, `q`, `initial`, `total` and `mode`. The `total` budget
includes initial evaluations. The runner shortens the last batch to the
remaining evaluation budget. `--profile standard` increases restart and
Monte Carlo budgets in the low-level GP adapters. Use a frozen experiment
configuration before running longer comparisons.

The smoke configuration covers Branin, Mixed Quadratic, Branin–Currin, the
constrained annulus, Noisy Quadratic, Hartmann6 and C2-DTLZ2. It exercises
the matched GP path and the Optuna GPSampler entry point separately. Ax uses
the default public generation strategy. Its initialization trials count
against the budget, and its multiple-trial request is reported as such.
BayBE and BoFire use library-managed batch recommendations. The evidence
shows the public batch count, while the result metadata identifies the batch
method. The initial experiments may include repeated settings when permitted.
For quantitative comparisons, fix the allowed repetition rules per problem and account for
any upstream rejection in the result report.

## Data contract

For a given problem, initial count and seed, the Runner generates the same
Sobol initial design across adapters, with equal-width bins on discrete axes.
The initial observed data and its SHA-256 ID are stored in every result.
Paired Gaussian noise in Noisy Quadratic uses a separate seeded stream
shared across strategies with the same batch schedule. Integer and nominal
categorical parameters use their respective public types. Candidate creation
sees the restricted search-space metadata and evaluated observations. An
entire batch is evaluated before the adapter receives its feedback.

The common constraint convention is feasible when all residuals are
nonnegative. The BoTorch acquisitions and Optuna trials receive the
corresponding nonpositive residual convention. Hypervolume uses the fixture
reference point across all participants. Each library's native acquisition
reference handling is part of its selected algorithm. Native objective
directions are retained in logged observations. Regret and hypervolume are
evaluated on the truth trajectory. Empty feasible history yields null regret
and zero hypervolume when defined.

JSONL output uses [schema version 1](common/result.schema.json). Every record contains the cell, seed,
distribution version, commit, environment, algorithm, batch method, initial
data and ID, evaluation count and cost, observations, metrics, timing, status
and error. The nested `trajectory` reuses
`robotorchan.benchmarks.persistence.trajectory_from_record`. Fast diagnostic
runs have the same record format as longer cells. Fit time is measured in the
low-level GP route and otherwise left null. Candidate wall time includes fit
when performed during candidate generation. The CSV contains the final
indicators, timing and status. Success counts and failure records are retained.
The CLI exits with a nonzero status if a cell fails, after writing its report.

## Scope and version pins

The lock pins the actual smoke distributions and their archive hashes. The
robotorchan code is identified by the checkout commit and installed separately.
The Phase 1 robotorchan reference was `3b0ed04`. This implementation is based on
`3627bae`, the main head at the start of Phase 3. External core versions remain
BoTorch 0.18.1, Ax 1.3.1, Optuna 5.1.0, BayBE 0.15.2 and BoFire 0.5.0.

The optional comparison dependencies are confined to this environment.
Additional execution adapters for isolated or specialist libraries, including
Vizier, Trieste, SMAC3, OpenBox and pymoo, need separate validation before their
quantitative comparison cells are used. The current adapter contract covers synchronous BO.
Pool AL, asynchronous evaluation and cost-budget stopping have their own
benchmark contracts. Statistical performance evaluation is covered in the optimization campaign.

## quantitative protocol

See the [Optimization campaign results](results/optimization/README.md) for the campaign report,
summary tables, learning curves and exact run configuration.

The [Optimization campaign configuration](optimization/comparison_campaign.json) lists 69 cells runnable with the
CPU benchmark adapters. Use the same lock and record separate campaigns for pilot
seeds 10–19 and final seeds 100–124. The process launcher retains an exit
record and worker log for every cell and seed. Start with a subset of cells
to estimate time and memory before allocating the remaining budget.

```sh
python -m benchmarks.cross_library.optimization.campaign \
  --problems branin --modes A \
  --libraries robotorchan botorch optuna random sobol \
  --seeds $(seq 100 124) --workers 4 --timeout 720 \
  --output-dir results/optimization-branin
python -m benchmarks.cross_library.optimization.analyze results/optimization-branin/results.jsonl \
  --manifest results/optimization-branin/manifest.json \
  --output-dir results/optimization-branin-report --plots
```

The analyzer checks for duplicate runs, mismatched initial observation
fingerprints and mixed software environments. `summary.csv` reports
completed, failed and missing results, feasibility and timing.
`paired.csv` reports final mean differences and 95% percentile intervals
from 10,000 seed-level paired bootstrap resamples where at least two finite
pairs are available. Mode A uses Sobol as reference, Mode B uses the
matched BoTorch cell, and Mode C uses Optuna TPE. Positive differences
favor the reference for regret and the candidate for hypervolume.
`curves.csv` and the plots show medians and interquartile ranges at complete
evaluation batches. Missing feasible regret is excluded from curve
quantiles and remains visible in finite-pair counts. Join missing records
to `jobs.jsonl` for timeout and process exit details. Concurrent wall
times are planning measurements and depend on run load.

When constrained runs are present, `feasibility.csv` reports the number of runs
that found a feasible point in the initial design, in later proposals, and in
later proposals after an entirely infeasible initial design. The median
violation fraction uses only post-initialization proposals and gives each
successful seed equal weight.

The five remaining Mode A specialist cells require SMAC3 (Mixed Quadratic
and Categorical Switch), pymoo (Branin–Currin), OpenBox (constrained
annulus), and Trieste (Hartmann6 q=4). Mode B for Ax requires matching
the generation strategy and transformations. Mode C for OSS Vizier and
TuRBO requires the corresponding adapters. The BoFire constrained default
cell also represents the identical Mode C setting.

## standalone comparisons

See the [Surrogate comparison](results/surrogates/README.md) and [acquisition optimizer comparison](results/acquisition_optimizers/README.md)
for fixed-split surrogate prediction, calibration metrics and fixed-acquisition
optimizer comparisons.

## advanced BO comparisons

See the [advanced BO benchmark campaigns](results/advanced_bo/README.md) for
high-dimensional trust-region BO, budgeted multi-fidelity BO, Safe BO, transfer BO,
combinatorial BO, preference BO, contextual BO, causal BO, decoupled BO,
input-robust BO, and lookahead BO. The report maps each planned area to an
executed comparison or a theoretical reference and includes seed-paired
estimates and reproducibility instructions.

All seven advanced BO runners retain their original CLI paths. Their implementations
live in `advanced_bo/`. This includes the multi-fidelity, transfer, combinatorial,
preference/contextual and combined advanced BO campaigns.
From `benchmarks/cross_library`, the equivalent module entry points are
`python -m benchmarks.cross_library.advanced_bo.turbo_comparison --help` and
`python -m benchmarks.cross_library.advanced_bo.safe_bo_comparison --help`.

## active learning comparisons

See the [Active learning comparison report](results/active_learning/README.md) for
paired label-budget experiments with regression, binary classification,
multiclass classification, ordinal regression and level-set estimation,
including batch selection and corrupted training feedback.

## API and workflow comparisons

The [API and workflow comparison report](results/workflows/README.md) compares public API calls,
DataFrame workflows, batching, history restoration, external evaluation,
extensibility and software adoption conditions with executable examples.

## practical dataset benchmarks

The [Real-data case study report](results/case_studies/README.md) covers budgeted candidate
selection and active learning on public engineering and materials datasets.
The paired offline runs include observed constraints, high-dimensional input,
and multiclass defect labels, with checksum-verified source data.

The [observational classification cases](results/case_studies/observational_classification/README.md) extend
the practical comparisons with ordinal wine quality and binary rice variety
benchmarks under small label budgets.

## cross-campaign analysis

The [Cross-campaign analysis](results/findings_and_validation/README.md) synthesizes the campaign
evidence, defines the limits of matched comparisons, documents the artifact
audit fix, and prioritizes follow-up work.

## reports and notebook

Read the [Japanese report](../../docs/benchmarks/cross_library/README.md) or
[English report](../../docs/benchmarks/cross_library/report_en.md). The
[reproduction guide](../../docs/benchmarks/cross_library/reproduction.md) links
the archived evidence, a [comparison notebook](../notebooks/cross_library_comparison.ipynb), and a
two-seed matched campaign.
