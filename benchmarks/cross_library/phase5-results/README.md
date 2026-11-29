# Phase 5 standalone surrogate and acquisition optimizer benchmarks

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

## Optimizer protocol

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

Use the environment setup in the [cross-library guide](../README.md), then run
the following from the repository root.

```sh
python benchmarks/cross_library/phase5.py \
  --seeds $(seq 100 124) --output-dir results/phase5
python benchmarks/cross_library/phase5_summary.py \
  results/phase5/results.jsonl results/phase5-summary
python benchmarks/cross_library/phase5_plot.py \
  results/phase5-summary/paired.csv results/phase5-summary/predictive-comparison.png
```

This first campaign covers one training size, one input dimension for each
suite and one noise level. Scaling by size and dimension, peak memory, a
noise-level sweep, additional probabilistic surrogates, and mixed or
constraint-aware optimizer comparisons are pending.
