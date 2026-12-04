# Surrogate and fixed-acquisition benchmarks

This campaign uses 25 seeds (100–124), CPU float64 tensors and one numerical
thread. The [manifest](manifest.json) records the benchmark code commit, profiles,
dependency versions and the hash of the existing benchmark lock file.

## Surrogate protocol

Each seed defines a single fixed training set and two held-out test sets per
task. Every model sees the same arrays. Six input coordinates are sampled
uniformly. The first two determine the latent signal and the other four are
nuisance dimensions. The shifted split moves the first coordinate to `[1, 2)`.
All models train on 96 observations and each split contains 128 fresh
observations. A Gaussian perturbation with standard deviation 0.15 is applied
before regression targets or class labels are constructed. The test labels and
targets stay out of fitting, calibration and hyperparameter selection.

Regression compares exact robotorchan and BoTorch SingleTaskGP and scikit-learn
Random Forest. Predictive Gaussian NLPD, nominal 95% coverage and interval width
use observation variance and noisy test targets. Random Forest contributes
point predictions. Classification compares the corresponding robotorchan
variational GP to scikit-learn Logistic Regression and Random Forest. The two
scikit-learn ordinal baselines treat each category as nominal and are scored
using ordinal metrics. GP classification uses 24 inducing points and 60
training epochs. Each forest uses 64 trees.

Binary Brier score uses the probability for class 1. The other Brier scores use
the sum over classes. ECE uses 15 equal-width bins of top-class confidence and
reports the weighted accuracy gap. Ranked Probability Score averages squared
cumulative-probability errors across the two ordinal thresholds. Ordinal MAE and
weighted kappa use the most probable label. Log loss uses the existing
robotorchan class-probability metric and its float64 floor for zero
probabilities. No post-hoc calibration is applied. Training time includes model
construction and fitting. Inference time covers one prediction call per split
on the fitted estimator in in-domain then shifted order.

## Shared fixed-acquisition optimizer protocol

For each seed, the benchmark fits one GP to the existing five-dimensional sparse
quadratic benchmark with 32 training points. At q=1 it fixes PosteriorMean as
the acquisition. At q=4 it fixes qSimpleRegret with 64 seeded QMC samples.
Each search receives the same posterior and acquisition for its seed and batch
size and warms the posterior cache before timing.

Direct BoTorch and robotorchan OriginalSpaceStrategy use the same five Sobol
initial conditions and a 40-iteration cap. Random and Sobol search each use 256
q-batches. The observed evaluation count records every q-batch forwarded
through the acquisition during optimization, including gradient calls.
The warm-up and final score verification are excluded from both timing and
counts. Returned q-batches are checked independently against the box bounds.
The local-search cap and sampling budgets imply different evaluation costs.
Read the attained acquisition values with the observed counts and run times.
The acquisition changes with q, so values at q=1 and q=4 have separate scales.

## Results and reproducibility

- [Run-level records](results.jsonl)
- [Run outcomes](outcomes.csv)
- [Metric summaries](summary.csv)
- [Paired mean differences and 95% bootstrap intervals](paired.csv)

Summaries use successful rows where the metric is defined. Paired differences
use each method minus its reference, with robotorchan GP as the surrogate
reference and direct BoTorch as the optimizer reference. Intervals use 10,000
whole-seed resamples over the intersection of successful seeds and are
descriptive. Fit timing repeats on both test-split rows because the splits
share one fitted model.

### Observed results

All 800 rows succeeded across the 25 seeds. They comprise 300 surrogate fits
scored on two test splits and 200 fixed-acquisition searches. Repeating the
campaign on the same code tree reproduced all non-timing fields exactly.
Some GP fits emitted numerical warnings including covariance jitter and
eigendecomposition fallback. The warnings did not stop the reported runs.
Timing measures shared-host wall time and is descriptive.

| Task | Method | Metric (lower is better) | In-domain median | Shifted median |
| --- | --- | --- | ---: | ---: |
| regression | botorch_gp | rmse | 0.1689 | 0.6614 |
| regression | robotorchan_gp | rmse | 0.1689 | 0.6614 |
| regression | sklearn_rf | rmse | 0.3355 | 0.9546 |
| binary | robotorchan_gp | brier | 0.1128 | 0.2140 |
| binary | sklearn_logistic | brier | 0.1849 | 0.5135 |
| binary | sklearn_rf | brier | 0.1148 | 0.2710 |
| multiclass | robotorchan_gp | brier | 0.4396 | 0.6106 |
| multiclass | sklearn_logistic | brier | 0.3964 | 0.9675 |
| multiclass | sklearn_rf | brier | 0.3050 | 0.5491 |
| ordinal | robotorchan_gp | ranked_probability_score | 0.1177 | 0.2064 |
| ordinal | sklearn_logistic | ranked_probability_score | 0.1642 | 0.3939 |
| ordinal | sklearn_rf | ranked_probability_score | 0.1045 | 0.2499 |

The plot compares each model with the corresponding robotorchan GP on the
same seed. A lower value favors the method on the displayed metric.

![Paired predictive metric differences on in-domain and shifted test sets](predictive-comparison.png)

The exact GP wrappers produced identical regression metrics on every seed and
test split. Direct BoTorch and OriginalSpaceStrategy returned identical
coordinates, scores and acquisition evaluation counts in all 50 seed/batch
comparisons.

| Acquisition | Method | Median attained value | Median evaluated q-batches |
| --- | --- | ---: | ---: |
| posterior_mean | botorch | 0.02013 | 43 |
| posterior_mean | robotorchan_original | 0.02013 | 43 |
| posterior_mean | robotorchan_random | -0.05225 | 256 |
| posterior_mean | robotorchan_sobol | -0.04347 | 256 |
| q_simple_regret | botorch | 0.02015 | 162 |
| q_simple_regret | robotorchan_original | 0.02015 | 162 |
| q_simple_regret | robotorchan_random | -0.01209 | 256 |
| q_simple_regret | robotorchan_sobol | -0.01146 | 256 |

Use the environment setup in the [cross-library guide](../../README.md), then run
the following from the repository root.

```sh
python -m benchmarks.cross_library.surrogates.surrogate_comparison \
  --seeds $(seq 100 124) --output-dir results/surrogate-comparison
python -m benchmarks.cross_library.common.comparison_summary \
  results/surrogate-comparison/results.jsonl results/surrogate-comparison-summary
python -m benchmarks.cross_library.surrogates.surrogate_comparison_plot \
  results/surrogate-comparison-summary/paired.csv results/surrogate-comparison-summary/predictive-comparison.png
```


## Surrogate scaling, noise and memory

The follow-up campaign uses a common maximum design for each task and seed,
then changes one factor at a time.

| Profile | Training rows | Input dimensions | Gaussian perturbation SD |
| --- | ---: | ---: | ---: |
| Reference | 96 | 6 | 0.15 |
| Training size 48 | 48 | 6 | 0.15 |
| Training size 192 | 192 | 6 | 0.15 |
| Input dimension 18 | 96 | 18 | 0.15 |
| Noise 0.30 | 96 | 6 | 0.30 |

Training sets are nested prefixes of the same 192-row draw. The held-out sets
stay fixed across training sizes. The 6D design uses the first six columns of
the 18D design, with the same first two signal coordinates and the same
targets. Noise profiles use the same standard-normal draws before rescaling
and thresholding. The follow-up reference uses the maximum-design RNG layout,
so its splits differ from those in the initial campaign above. Models still
fit independently by seed and receive identical data within each profile.

RSS is the Linux process high-water mark in MiB. An isolated worker handles
one model fit and both test splits. Pre-fit RSS includes imports and data
preparation. Fit-phase peak RSS includes that baseline and model construction
and training. The worker peak also covers both prediction and scoring passes.
RSS includes resident shared mappings. These figures describe each worker
under the recorded environment. The two split rows repeat each worker's
memory and fit measurements. Use the in-domain row when counting unique fits.
The campaign uses six single-threaded workers, so measured wall times can
reflect shared-host contention.

- [Scaling manifest](scaling/manifest.json)
- Raw metrics for [reference](scaling/reference.jsonl), [n=48](scaling/n48.jsonl),
  [n=192](scaling/n192.jsonl), [18 dimensions](scaling/d18.jsonl), [noise 0.30](scaling/noise030.jsonl)
- Summaries for [reference](scaling/reference/summary.csv), [n=48](scaling/n48/summary.csv),
  [n=192](scaling/n192/summary.csv), [18 dimensions](scaling/d18/summary.csv),
  [noise 0.30](scaling/noise030/summary.csv)
- [Differences from reference conditions within each model](scaling/paired-profiles.csv)

The profile differences are candidate profile minus follow-up reference, with
10,000 paired bootstrap resamples over matching successful seeds.
The chart shows medians and interquartile ranges for two representative tasks.
All four tasks are included in the tables. Near-identical RSS series can overlap
in the plot, particularly the two exact GP regression wrappers.

![Fit time and process RSS by training-set size](scaling/training-size.png)

### Observed scaling results

All 1,500 fits and 3,000 test-split rows succeeded across the 25 seeds.
Numerical warnings included covariance jitter and eigendecomposition fallback.
The exact robotorchan and BoTorch GP regression metrics matched in all 250
profile, seed and test-split pairs. The table shows in-domain medians for
the robotorchan GP in each task.

| Task | Metric | n=48 | Reference | n=192 | 18 dimensions | Noise 0.30 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| regression | rmse | 0.2206 | 0.1775 | 0.1645 | 0.1980 | 0.3477 |
| binary | brier | 0.1237 | 0.1159 | 0.1156 | 0.1170 | 0.1389 |
| multiclass | brier | 0.4533 | 0.4271 | 0.4005 | 0.4631 | 0.4786 |
| ordinal | ranked_probability_score | 0.1221 | 0.1112 | 0.1043 | 0.1167 | 0.1248 |

| robotorchan GP | Resource metric | n=48 | Reference | n=192 |
| --- | --- | ---: | ---: | ---: |
| regression | Fit wall time (s) | 0.977 | 1.071 | 1.135 |
| regression | Fit peak RSS (MiB) | 363.6 | 364.3 | 367.4 |
| multiclass | Fit wall time (s) | 3.271 | 3.516 | 4.519 |
| multiclass | Fit peak RSS (MiB) | 409.9 | 410.0 | 420.1 |

### Reproduce the follow-up

Use the same pinned Linux setup as above.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.cross_library.surrogates.surrogate_scaling \
  --seeds $(seq 100 124) --workers 6 --output-dir results/surrogate-scaling
python -m benchmarks.cross_library.surrogates.surrogate_scaling_report \
  results/surrogate-scaling results/surrogate-scaling-report
python -m benchmarks.cross_library.surrogates.surrogate_scaling_plot \
  results/surrogate-scaling-report results/surrogate-scaling-report/training-size.png
```


## External probabilistic GP baselines

This campaign reuses the original fixed-split predictive dataset for each seed.
Scikit-learn GP regression uses an isotropic Matérn-5/2 kernel with a learned
amplitude, a WhiteKernel noise term and output standardization. A regression
sensitivity run gives Matérn one length scale per feature (ARD) while keeping
the initial length scale at 0.4 and the rest of the setup fixed. Predictive
variance includes learned observation noise. The scikit-learn GP classifier uses
the Laplace approximation with a logistic link and the same type of smooth
kernel. It uses one-vs-rest for three classes, so its ordinal scores come from a
nominal classifier evaluated with ordinal metrics. robotorchan uses the same
exact and variational models and settings as the first campaign.
These results compare fitted predictive recipes, including their kernel and
likelihood choices. They use both in-domain and shifted test sets. Kernel
optimization emitted bound warnings and GP calculations emitted numerical
warnings. The report retains their successful predictions.

- [Probabilistic baseline manifest](probabilistic/manifest.json)
- [Raw predictive metrics](probabilistic/results.jsonl)
- [Predictive summaries](probabilistic/summary.csv)
- [Seed-paired differences from robotorchan GP](probabilistic/paired.csv)

### Observed probabilistic baseline results

All 450 predictive evaluations succeeded. All 200 robotorchan rows matched
the initially published results outside the measured timings.

| Task | Metric | robotorchan in-domain | scikit-learn in-domain | robotorchan shifted | scikit-learn shifted |
| --- | --- | ---: | ---: | ---: | ---: |
| regression | rmse | 0.1689 | 0.5004 | 0.6614 | 0.9846 |
| binary | brier | 0.1128 | 0.1605 | 0.2140 | 0.3487 |
| multiclass | brier | 0.4396 | 0.4147 | 0.6106 | 0.6459 |
| ordinal | ranked_probability_score | 0.1177 | 0.1634 | 0.2064 | 0.2471 |

| scikit-learn ARD regression | In-domain median | Shifted median |
| --- | ---: | ---: |
| rmse | 0.1738 | 0.8357 |
| nlpd | -0.3403 | 1.1121 |
| coverage_95 | 0.9453 | 1.0000 |
| mean_interval_width | 0.6632 | 3.7634 |

The ARD fit reduced the in-domain median RMSE relative to the isotropic
scikit-learn recipe. Its shifted test split had broader prediction intervals
and higher error than its in-domain split.

### Reproduce the probabilistic baseline campaign

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.cross_library.surrogates.probabilistic_surrogate_comparison \
  --seeds $(seq 100 124) --output-dir results/probabilistic-surrogates
python -m benchmarks.cross_library.common.comparison_summary \
  results/probabilistic-surrogates/results.jsonl results/probabilistic-surrogates-report
```
