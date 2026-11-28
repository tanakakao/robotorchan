# Phase 4 cross-library BO benchmark

The standard campaign has **719 of 1,725 trial records** (719 successful). Results cover all 25 seeds in **28 of 69 configurations**. 1,006 scheduled trial records are pending.

| Mode | Configurations with all 25 records | Planned |
| --- | ---: | ---: |
| A | 25 | 57 |
| B | 2 | 8 |
| C | 1 | 4 |

## Results

- [Final values, feasibility and run counts](summary.csv)
- [Paired mean differences and 95% intervals](paired.csv)
- [Learning curve quantiles by evaluation count](curves.csv)
- [Trial conditions and seeds](manifest.json)

### Branin, Mode A

All methods started with the same eight observations per seed and stopped after 48 evaluations. Smaller Simple Regret is better. Quartiles are over seeds.

| Method | Successful | Median | P25 | P75 |
| --- | ---: | ---: | ---: | ---: |
| baybe | 25/25 | 0.000280693 | 0.000193855 | 0.00124772 |
| robotorchan | 25/25 | 0.000493441 | 0.000200208 | 0.00187252 |
| ax | 25/25 | 0.00148246 | 0.000911438 | 0.00324917 |
| bofire | 25/25 | 0.0015586 | 0.000766326 | 0.00378273 |
| botorch | 25/25 | 0.00158523 | 0.00045301 | 0.00708308 |
| optuna | 25/25 | 0.273569 | 0.151186 | 0.546262 |
| random | 25/25 | 0.597681 | 0.306775 | 1.39811 |
| sobol | 25/25 | 0.631194 | 0.296712 | 1.56571 |

![Branin Mode A: Simple Regret by evaluation count](figures/branin-q1-n8-b48-A.png)

### Matched and best-practice configurations

On Branin, the matched robotorchan and BoTorch qLogEI runs returned exactly the same 1,000 proposed points across all 25 seed pairs. The comparison uses candidate coordinates and objective values.

| Problem | Mode | Method | Reference | Metric | Pairs | Mean difference [95% interval] |
| --- | --- | --- | --- | --- | --- | --- |
| branin | B | robotorchan | botorch | simple_regret | 25 | 0 [0, 0] |
| branin | C | optuna-gp | optuna | simple_regret | 25 | -0.45973 [-0.64245, -0.29971] |

### Learning curves

- [branin-q1-n8-b48-A](figures/branin-q1-n8-b48-A.png)
- [branin-q1-n8-b48-B](figures/branin-q1-n8-b48-B.png)
- [branin-q1-n8-b48-C](figures/branin-q1-n8-b48-C.png)
- [branin_currin-q1-n12-b72-A](figures/branin_currin-q1-n12-b72-A.png)
- [c2_dtlz2-q1-n12-b72-A](figures/c2_dtlz2-q1-n12-b72-A.png)
- [categorical_switch-q1-n8-b48-A](figures/categorical_switch-q1-n8-b48-A.png)
- [constrained_annulus-q1-n8-b48-A](figures/constrained_annulus-q1-n8-b48-A.png)
- [hartmann6-q1-n12-b64-A](figures/hartmann6-q1-n12-b64-A.png)
- [hartmann6-q4-n12-b64-A](figures/hartmann6-q4-n12-b64-A.png)
- [mixed_quadratic-q1-n12-b60-A](figures/mixed_quadratic-q1-n12-b60-A.png)
- [noisy_quadratic-q1-n8-b48-A](figures/noisy_quadratic-q1-n8-b48-A.png)

## Reproduction and interpretation

The runs used [b72f9e4](https://github.com/tanakakao/robotorchan/commit/b72f9e49381d5d7f36c1a1a34a55e88f29c243dc), the pinned Linux x86-64 Python 3.12 lock, CPU float64, one thread per worker and seeds 100–124. The reference is Sobol in Mode A, BoTorch in Mode B and Optuna TPE in Mode C. The 95% intervals use 10,000 paired bootstrap resamples at the seed level. Differences favor the candidate below zero for regret and above zero for hypervolume.

For noisy problems, regret uses latent objective values. For constrained problems, the paired regret statistic uses seeds with a feasible point in both runs. Use the feasibility and failed or missing counts in the summary when interpreting these comparisons. The intervals are reported individually without a multiple-comparison adjustment.

The campaign recorded wall time under concurrent load. A separate timing run is required for an end-to-end timing comparison under matched load.

Specialist adapter cases listed in the [protocol](../README.md) are outside the 69 configurations. See the protocol for the campaign and analysis commands.
