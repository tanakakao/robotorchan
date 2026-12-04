# active learning comparisons

Each trial starts with 12 labeled points and buys eight more labels on a
two-dimensional synthetic problem. Every label costs one unit, including the
initial labels. For each scenario and seed, all policies share the initial
observations, the fixed 96-point Sobol query pool and the 256-point holdout.
Each classification start is drawn from the initial-data generator until its
observed labels include every class. Pool labels are revealed only after
selection. Holdout data never enter fitting or acquisition scores.

| Scenario | Oracle and primary metric | Comparison |
| --- | --- | --- |
| Regression | Smooth sinusoidal response with Gaussian measurement noise of standard deviation 0.1, scored by holdout RMSE | Random, robotorchan posterior variance at q=1 and q=2, scikit-learn predictive variance |
| Binary classification | Sign of a nonlinear score, assessed by binary Brier score | Random, entropy at q=1 and q=2, scikit-learn GP entropy, joint BALD at q=2 |
| Multiclass classification | Three nominal classes from the argmax of three nonlinear scores, assessed by log loss | Random, robotorchan GP entropy at q=1 and q=2, scikit-learn GP entropy |
| Ordinal regression | Three ordered categories with thresholds −0.5 and 0.5, assessed by ranked probability score | Random, robotorchan ordinal GP entropy at q=1 and q=2, scikit-learn nominal GP entropy |
| Level set | Sign of a continuous sinusoidal margin with access to real-valued training marginals, assessed by sign error | Random and Straddle on the finite pool, scikit-learn pool Straddle, continuous uniform and continuous Straddle |
| Binary label noise | Independent 15% training-label flips, evaluated against clean binary labels by Brier score | Random, robotorchan GP entropy, scikit-learn GP entropy |
| Binary input uncertainty | Each training label uses a latent input perturbed by clipped Gaussian displacement of standard deviation 0.08 per coordinate, evaluated at clean nominal input | Random, robotorchan GP entropy, scikit-learn GP entropy |

All policies refit from scratch after each completed batch. Random pool
policies use the same robotorchan model as their active counterparts. The
robotorchan classifiers use their public variational GP wrappers and 20 fit
epochs. The scikit-learn policies reuse the standalone surrogate GP baselines. Classifiers
use Laplace inference and one-vs-rest for three classes. The nominal ordinal
baseline's probabilities are scored using the known class order. These
library comparisons change both the model and fitted uncertainty. Entropy
is computed by the benchmark using the public scikit-learn probabilities.
The supplementary scikit-activeml campaign uses public
`UncertaintySampling(method="entropy")` with a probabilistic
`ParzenWindowClassifier` (RBF gamma 8, class prior 0.1). Its random policy
refits the same classifier. Both specialist policies run at q=1 in five
classification scenarios and treat the three ordinal categories as
nominal during fitting and acquisition.

The robotorchan regression policies rank latent posterior variance or use
latent standard deviation in Straddle. The scikit-learn GP includes a
learned `WhiteKernel` in its predictive variance. Its constant contribution
preserves within-fit variance rankings and can change rankings for
Straddle, which also uses distance from the level. The regression
predictive interval metrics for both libraries include observation noise.

The q=2 variance and entropy policies take the two highest marginal
scores from the same fitted model before observing either label. Joint
BALD scores 66 distinct pairs formed from the 12 highest-entropy
candidates with 16 posterior samples. This limits the pair search while
allowing it to account for redundancies between two labels.
The continuous level-set policies can propose anywhere in the unit square.
Straddle optimizes the public acquisition with q=1, three restarts and 32
raw samples. A numerical repeat within 1e−6 triggers a fresh candidate
sample. The run ledger labels these fallbacks.

The noise and input-displacement cases evaluate ordinary learning policies
under corrupted training feedback. Their held-out targets use the clean
labels. They do not provide either policy with the flip indicators or
displaced coordinates. Clean and corrupted runs can have different
initial designs because initialization requires every observed class.

## Metrics and uncertainty

- Regression records RMSE, MAE, negative log predictive density, 95% interval
  coverage and width. Integrated latent posterior variance is reported
  for robotorchan.
- Classification records accuracy, balanced accuracy, macro-F1,
  log loss, Brier score and top-label ECE. Binary tasks add AUROC and
  average precision. Ordinal tasks add class-index MAE, quadratic weighted
  kappa, the ranked probability score and cumulative-event ECE.
- Level set records sign error, sign error within 0.10 of the true level,
  and threshold MAE from the estimated crossing on a fixed grid of 32
  horizontal and 65 vertical positions.
- The normalized area under the primary loss curve (AULC) uses trapezoids
  at 12, 14, 16, 18 and 20 paid labels, so q=1 and q=2 use the same
  checkpoints. Lower is better. Threshold reach uses each policy's
  observed checkpoints, so q=1 has finer temporal resolution. The targets
  are RMSE ≤0.30, binary Brier ≤0.18, multiclass log loss ≤0.80,
  ordinal ranked probability score ≤0.14 and level-set error ≤0.10.
  A target achieved by the initial design counts at 12 labels, and the
  labels-to-threshold statistic is conditional on reaching the target.
- Confidence intervals resample 10,000 paired seed differences for each
  comparison and metric. Intervals are descriptive and pointwise. Timing
  includes fit and candidate proposal totals separately. Predictive
  evaluation and oracle scoring are outside proposal timing. The primary
  campaign used four workers and the scikit-activeml campaign used two,
  with one numeric thread per worker on the same CPU host.
- Calibration tables use ten fixed bins, pooling predictions from
  completed final checkpoints at 20 labels. The reliability curves use
  positive-class probabilities for binary, confidence in the chosen class
  for multiclass and both cumulative probabilities for ordinal.
  Per-seed ECE and proper scores remain in the summary.


## Results at 20 paid labels

All 950 planned runs completed across 25 seeds, including 700 primary
and 250 scikit-activeml trials. Replays of primary seeds 100 and 115
reproduced all 56 histories and calibration records outside elapsed time.
The reports retain warning categories. In particular, 46 trials recorded
a scikit-learn convergence warning and one recorded a runtime warning.
Performance estimates apply to the two-dimensional fixtures and short
label budget used here.

| Selected paired contrast | Metric | Mean difference [95% interval] |
| --- | --- | ---: |
| Regression, robotorchan variance q=1 minus random | RMSE | −0.0771 [−0.1081, −0.0485] |
| Regression, robotorchan variance q=2 minus q=1 | RMSE | +0.0144 [+0.0028, +0.0276] |
| Binary, robotorchan entropy q=1 minus random | Brier | −0.0149 [−0.0239, −0.0063] |
| Binary, joint BALD q=2 minus marginal entropy q=2 | Brier | +0.0015 [−0.0058, +0.0091] |
| Multiclass, robotorchan entropy q=1 minus scikit-learn entropy | Log loss | +0.0962 [+0.0633, +0.1280] |
| Multiclass, robotorchan entropy q=1 minus scikit-activeml entropy | Log loss | +0.1125 [+0.0928, +0.1307] |
| Ordinal, robotorchan entropy q=1 minus scikit-learn entropy | Ranked probability score | −0.0011 [−0.0083, +0.0062] |
| Ordinal, robotorchan entropy q=1 minus scikit-activeml entropy | Ranked probability score | −0.0141 [−0.0211, −0.0079] |
| Level set, continuous Straddle minus continuous random | Sign error | +0.0444 [+0.0217, +0.0678] |
| Binary label noise, robotorchan entropy q=1 minus random | Brier | −0.0082 [−0.0207, +0.0043] |
| Binary input displacement, robotorchan entropy q=1 minus random | Brier | −0.0051 [−0.0148, +0.0042] |

Regression variance selection improved mean RMSE over random selection.
The q=2 variant refitted four fewer times and had slightly higher RMSE
than q=1 at the same label count. The q=1 95% predictive intervals
covered 87.6% of held-out responses on average. The mean integrated
latent variance decreased by 0.0938 with q=1 variance selection and
0.0667 with random selection. In level-set estimation, the corresponding
reductions were 0.0124 for pool Straddle and 0.0121 for pool random, and
0.0114 for continuous Straddle and 0.0119 for continuous random. These
are reductions in model uncertainty over the common holdout.

For multiclass log loss, both external entropy policies had lower scores
than the robotorchan entropy policy on this fixture. Within the
scikit-activeml Parzen learner, switching from random to entropy
increased mean final log loss by 0.0392 [0.0036, 0.0704].
For ordinal regression, robotorchan q=2 entropy lowered the mean
normalized RPS curve area relative to random by 0.0042
[0.0007, 0.0077] in the direction of improvement. Its final RPS
interval against random included zero. Ordinal calibration varies by
cutoff and should be read alongside RPS and the reliability curves.

Continuous Straddle had higher mean final error than continuous random on
the sinusoidal boundary. The normalized loss-curve interval for that
contrast included zero. In the two corrupted binary scenarios the
intervals for the entropy-versus-random Brier contrasts included zero,
while the clean binary scenario favored entropy. Each contrast compares
policies within its own scenario and initial design.

### Multiclass performance by class

The class-wise tables report precision, recall, F1 and one-vs-rest Brier
score at 20 paid labels for all six policies. They include the held-out
class counts and the counts of predictions and correct predictions.
Precision is zero when the policy makes no predictions for a class.
The seed-level table comes from refitting on the original initial data
and queried labels. Each refit checks the stored overall scores before
reporting class-wise metrics. Among the three q=1 entropy policies, class
1 had the lowest mean F1 for each library. Its mean F1 was 0.629 for
robotorchan, 0.650 for scikit-learn and 0.668 for scikit-activeml.

## Artifacts and reproduction

- [Primary execution manifest](manifest.json) and
  [scikit-activeml execution manifest](specialist/manifest.json)
- Seed-level histories for [regression](regression.jsonl),
  [binary](binary.jsonl), [multiclass](multiclass.jsonl), [ordinal](ordinal.jsonl),
  [level set](level_set.jsonl), [label noise](binary_label_noise.jsonl) and
  [input uncertainty](binary_input_uncertainty.jsonl)
- scikit-activeml histories for [binary](specialist/binary.jsonl),
  [multiclass](specialist/multiclass.jsonl), [ordinal](specialist/ordinal.jsonl),
  [label noise](specialist/binary_label_noise.jsonl) and
  [input uncertainty](specialist/binary_input_uncertainty.jsonl)
- [Final scores, success rates, AULC and timings](summary.csv)
- [Paired differences and uncertainty](paired.csv)
- [Learning-curve checkpoints and quartiles](curves.csv)
- [Reliability bin counts and scores](calibration.csv)
- [Multiclass scores per seed and class](multiclass-per-class.csv)
  and [class-wise distributions](multiclass-per-class-summary.csv)

![Active learning curves by label budget](learning-curves.png)

![Final classification reliability curves](calibration.png)

Run from the repository root in the [pinned CPU environment](../../README.md#reproduce-the-smoke-run).

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=src
python -m benchmarks.cross_library.active_learning.active_learning_comparison --output results/active-learning --workers 4
python -m pip install --no-deps --require-hashes \
  -r benchmarks/cross_library/requirements/requirements-active-learning-specialist.lock
python -m benchmarks.cross_library.active_learning.active_learning_comparison --specialist --output results/active-learning-specialist --workers 2
python -m benchmarks.cross_library.active_learning.active_learning_comparison_report results/active-learning results/active-learning-report \
  --specialist results/active-learning-specialist
python -m benchmarks.cross_library.active_learning.active_learning_multiclass_report \
  results/active-learning results/active-learning-multiclass --specialist results/active-learning-specialist
```

For a fast replay add `--seeds 100 115` to both runner commands.
For the core report alone, run the first benchmark command and omit
`--specialist` from the report command. The analyzer
checks the full experiment grid, paid-label counts, shared design hash,
distinct in-domain queries and their disclosed labels. The raw histories
retain numerical warning categories and structured errors.

## References

- [robotorchan active learning benchmark guide](../../../../docs/benchmarks/active_learning.md)
- [scikit-learn Gaussian process regression](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html)
- [scikit-learn Gaussian process classification](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessClassifier.html)
- [scikit-activeml entropy uncertainty sampling](https://scikit-activeml.github.io/development/generated/sphinx_gallery_examples/1-pool-classification/plot-UncertaintySampling-Uncertainty_Sampling_%28US%29_with_Entropy.html)
- [Gotovos et al., Active Learning for Level Set Estimation](https://ijcai.org/proceedings/2013/202)
- [Kirsch et al., BatchBALD](https://proceedings.neurips.cc/paper/2019/hash/95323660ed2124450caaac2c46b5ed90-Abstract.html)
