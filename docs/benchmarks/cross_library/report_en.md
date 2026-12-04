# Cross-library benchmarks for Bayesian optimization and active learning

[日本語レポート](README.md) · [Reproduction guide](reproduction.md) · [Executable notebook](../../../benchmarks/notebooks/cross_library_comparison.ipynb) · [Final verification](verification.md)

These benchmarks evaluate robotorchan's BoTorch-compatible execution paths, documented library configurations, standalone surrogates and acquisition optimizers, active learning, and practical tasks built from public data. The core BO comparisons cover BoTorch, Ax, Optuna, BayBE, and BoFire. Selected classification comparisons include scikit-learn and scikit-activeml. The campaign manifests record the exact combinations of methods and problems.

## Comparison design

| Comparison | Shared conditions | Interpretation |
| --- | --- | --- |
| Mode A (standard configuration) | Problem, initial observations, and evaluation budget with each adapter's standard configuration | Differences across complete recipes, including the surrogate, acquisition function, search, and API |
| Mode B (algorithm-matched configuration) | Shared conditions plus aligned model, fit, acquisition, and candidate search where supported | Agreement of predictions or candidates under the specified implementation settings |
| Mode C (recommended configuration) | Shared conditions with a configuration specified before the comparison | Impact of switching to that configuration on the given problem |
| Standalone models and acquisition optimizers | Training and test splits, or a fixed model, posterior, and acquisition function | Predictive properties, or the quality and cost of acquisition optimization |
| Active learning and practical tasks | Shared initial data and a common budget expressed in evaluations, labels, or cost | Policy differences under the specified candidate pools and cost assumptions |

## Results

| Question | Measured result | Evidence |
| --- | --- | --- |
| Do matched BO implementations agree? | The Mode B robotorchan and BoTorch Branin runs generated the same 1,000 proposed points across 25 seed pairs. The configured mixed-variable paths in Mode A also agreed on all 1,200 proposals | [Optimization](../../../benchmarks/cross_library/results/optimization/README.md) |
| How many planned trials yielded results? | Of 1,725 planned Phase 4 trials, 1,699 succeeded, two failed with a record, and 24 timed out before producing a trial record. The timeouts all occurred in the tested BoFire Branin–Currin configuration | [Trial outcome ledger](../../../benchmarks/cross_library/results/optimization/trial-outcomes.csv) |
| Do the model and optimizer agree separately? | Matched exact GPs agreed on regression metrics. With a fixed acquisition, the direct BoTorch and robotorchan optimizer paths agreed on coordinates, values, and evaluation counts across 50 pairs | [Surrogates](../../../benchmarks/cross_library/results/surrogates/README.md) · [Acquisition optimizers](../../../benchmarks/cross_library/results/acquisition_optimizers/README.md) |
| What was the trade-off for advanced BO? | The input-perturbation-aware policy lowered mean deployment regret by 0.0902. The two-step lookahead regret interval against LogEI included zero, and the mean cumulative proposal-time difference was +27.36 seconds | [Advanced BO](../../../benchmarks/cross_library/results/advanced_bo/README.md) |
| Did active learning improve predictions? | Variance acquisition in synthetic regression and entropy acquisition in binary classification improved RMSE and Brier score, respectively, against random acquisition. On the tested multiclass task, scikit-learn and scikit-activeml achieved lower log loss than the compared robotorchan policy | [Active Learning](../../../benchmarks/cross_library/results/active_learning/README.md) |
| What workflow operations were exercised? | The examples ran low-level, Factory, and Study paths, along with external library paths. They demonstrated trial ID exchange with an external evaluator and rebuilding a Study from its history | [Workflows](../../../benchmarks/cross_library/results/workflows/README.md) |
| What was tested on public data? | Ten cases from eight public datasets produced 1,125 completed trials. The designated matched BoTorch and robotorchan configurations generated identical trajectories in all 175 seed pairs across seven cases | [Case Studies](../../../benchmarks/cross_library/results/case_studies/overview.md) |

Two follow-up cases evaluated ordinal red wine quality and binary rice variety classification with small label budgets, completing 200 runs. Entropy acquisition increased the ranked probability score for the ordinal GP on wine and increased AUROC for logistic regression on rice. [Observational classification cases](../../../benchmarks/cross_library/results/case_studies/observational_classification/README.md)

## Implications for library and policy selection

- **Model and acquisition control.** The robotorchan Factory path allows users to work with explicit components, including BoTorch posteriors and acquisitions. For tabular input, external experiment tracking, or persistence, compare the data formats and storage contracts of Study, BayBE, BoFire, Optuna, and Ax. The tested Study restoration path restores trial history. Exact continuation of model and random state was outside the test. [API evidence](../../../benchmarks/cross_library/results/workflows/README.md)
- **Constraints.** The violation rate for adaptive evaluations should accompany final feasible regret. From random search to the GP policy, the violation rate fell from 63.7% to 6.0% for the building heating limit, and rose from 81.0% to 88.5% for the concrete slump limits. [Practical results](../../../benchmarks/cross_library/results/case_studies/overview.md)
- **Labels and measurement costs.** For the steel variational GP, entropy acquisition raised mean macro-F1 by 0.081 and mean log loss by 0.109. For the titanium partial-measurement case, coupled EPIG had a lower confirmed hypervolume gap at both tested cost ratios. For the three recommended settings, the paired intervals for oracle hypervolume included zero at both ratios. Use the metric that corresponds to the decision the workflow must support. [Steel case](../../../benchmarks/cross_library/results/case_studies/learning/README.md) · [Titanium case](../../../benchmarks/cross_library/results/case_studies/cost/README.md)

## Limits of the evidence

The results apply to the pinned versions, configurations, budgets, and comparison sets. Pointwise intervals use paired seeds with available metrics. Each report states the sample size for its contrast. Timing depends on the host, concurrency, and measured operations. The practical experiments query fixed catalogs and do not establish deployment performance. The building truth values come from a simulator, and the titanium cost ratios are assumptions used for an offline sensitivity analysis.

The project reproduced a preference GP initialization failure and multiclass GP numerical warnings. See the [technical synthesis](../../../benchmarks/cross_library/results/findings_and_validation/README.md) for diagnostic conditions and development priorities. Data citations, methodology references, and environment setup are linked in the [reproduction guide](reproduction.md) and individual campaign reports.
