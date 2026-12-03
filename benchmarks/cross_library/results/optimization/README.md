# Phase 4 cross-library BO benchmark

The standard campaign has **1,701 of 1,725 trial records** (1,699 successful). Results cover all 25 seeds in **68 of 69 configurations**. 24 scheduled trial records are missing.

This coverage comprises 1,670 separately executed runs and 31 results reused across identical configurations.

| Mode | Configurations with all 25 records | Planned |
| --- | ---: | ---: |
| A | 56 | 57 |
| B | 8 | 8 |
| C | 4 | 4 |

**1,725/1,725 planned seeds have a recorded outcome** (1,701 benchmark records and 24 worker timeouts without a record). 0 seeds are pending. The [trial outcome table](trial-outcomes.csv) lists the counts by configuration.

## Results

- [Final values, feasibility and run counts](summary.csv)
- [Paired mean differences and 95% intervals](paired.csv)
- [Learning curve quantiles by evaluation count](curves.csv)
- [Trial conditions and seeds](manifest.json)

The metric tables and curves use successful trials with the required metric. The summary shows successful trials, recorded runner failures and missing records for every configuration.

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

![Branin Mode A: Simple Regret by evaluation count](../../optimization-results/figures/branin-q1-n8-b48-A.png)

### Mode A results by problem

The table includes conditions with all 25 trial records. The full CSVs above include every planned condition.
A run can finish without a feasible point. The feasible-run and finite-metric counts distinguish this case.
The interval is for the paired mean difference relative to Sobol. The median and IQR describe the method itself.

#### branin_currin, q=1

Two objectives with a fixed reference point. Larger hypervolume is better. Complete configurations: 6 of 7.

| Method | Algorithm | Metric | Success | Feasible runs | Finite final results | Final median [IQR] | Difference vs. Sobol [95% interval] |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ax | Client:default_generation_strategy | hypervolume | 25/25 | 25 | 25 | 4529.94 [4525.67, 4531.47] | 38.6921 [31.2048, 46.7053] (n=25) |
| baybe | Campaign:default_recommender | hypervolume | 25/25 | 25 | 25 | 4534.9 [4534.57, 4535.11] | 45.6554 [38.5934, 53.2801] (n=25) |
| botorch | qLogNEHVI | hypervolume | 25/25 | 25 | 25 | 4534.86 [4531.48, 4535.49] | 44.1928 [36.4443, 52.3631] (n=25) |
| optuna | TPESampler | hypervolume | 25/25 | 25 | 25 | 4516.02 [4510.51, 4521.44] | 23.0544 [14.755, 31.338] (n=25) |
| robotorchan | qLogNEHVI | hypervolume | 25/25 | 25 | 25 | 4534.86 [4531.48, 4535.49] | 44.1928 [36.4443, 52.3631] (n=25) |
| sobol | sobol | hypervolume | 25/25 | 25 | 25 | 4497.08 [4475.62, 4502.53] | Reference |

#### c2_dtlz2, q=1

Two objectives with an outcome constraint. Hypervolume uses only feasible observations. Complete configurations: 4 of 4.

| Method | Algorithm | Metric | Success | Feasible runs | Finite final results | Final median [IQR] | Difference vs. Sobol [95% interval] |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ax | Client:default_generation_strategy | hypervolume | 23/25 | 23 | 23 | 0.203754 [0.155404, 0.330816] | 0.116073 [0.0780607, 0.155039] (n=23) |
| botorch | qLogNEHVI | hypervolume | 25/25 | 25 | 25 | 0.375249 [0.363186, 0.377586] | 0.243551 [0.226507, 0.262459] (n=25) |
| robotorchan | qLogNEHVI | hypervolume | 25/25 | 25 | 25 | 0.375249 [0.363186, 0.377586] | 0.243551 [0.226507, 0.262459] (n=25) |
| sobol | sobol | hypervolume | 25/25 | 24 | 25 | 0.134532 [0.101215, 0.148575] | Reference |

#### categorical_switch, q=1

Fixed categorical levels in the search space. The two baselines are random sampling and scrambled Sobol. Complete configurations: 5 of 5.

| Method | Algorithm | Metric | Success | Feasible runs | Finite final results | Final median [IQR] | Difference vs. Sobol [95% interval] |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| baybe | Campaign:default_recommender | simple_regret | 25/25 | 25 | 25 | 6.83418e-07 [1.88682e-07, 3.09081e-06] | -0.000385905 [-0.000624751, -0.000191322] (n=25) |
| bofire | SoboStrategy | simple_regret | 25/25 | 25 | 25 | 1.45246e-07 [2.32848e-08, 5.32939e-07] | -0.000388076 [-0.000627106, -0.000193523] (n=25) |
| random | random | simple_regret | 25/25 | 25 | 25 | 0.000454593 [5.33557e-05, 0.00172511] | 0.000847298 [0.000322243, 0.00146353] (n=25) |
| robotorchan | qLogEI | simple_regret | 25/25 | 25 | 25 | 1.0802e-07 [3.14427e-09, 3.6138e-06] | -0.000381305 [-0.000621868, -0.000184341] (n=25) |
| sobol | sobol | simple_regret | 25/25 | 25 | 25 | 9.69558e-05 [3.95649e-05, 0.000543952] | Reference |

#### constrained_annulus, q=1

An unknown outcome constraint defines an annular feasible region. A nonfinite final regret indicates that no feasible point was found. Complete configurations: 6 of 6.

| Method | Algorithm | Metric | Success | Feasible runs | Finite final results | Final median [IQR] | Difference vs. Sobol [95% interval] |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ax | Client:default_generation_strategy | simple_regret | 25/25 | 25 | 25 | 0.00020515 [7.1883e-05, 0.000489158] | -0.0179317 [-0.0245649, -0.0118343] (n=25) |
| bofire | SoboStrategy | simple_regret | 25/25 | 25 | 25 | 0.0298913 [0.014637, 0.0670167] | 0.0222379 [0.00829891, 0.0368836] (n=25) |
| botorch | qLogNEI | simple_regret | 25/25 | 25 | 25 | 0.000172193 [8.07286e-05, 0.00047327] | -0.0178581 [-0.0245049, -0.0117922] (n=25) |
| optuna | TPESampler | simple_regret | 25/25 | 25 | 25 | 0.0110617 [0.00368498, 0.0204916] | -0.00553767 [-0.0136827, 0.00213251] (n=25) |
| robotorchan | qLogNEI | simple_regret | 25/25 | 25 | 25 | 0.000172193 [8.07286e-05, 0.00047327] | -0.0178581 [-0.0245049, -0.0117922] (n=25) |
| sobol | sobol | simple_regret | 25/25 | 25 | 25 | 0.014637 [0.00423641, 0.02616] | Reference |

#### hartmann6, q=1

A six-dimensional continuous objective. Each configuration uses the same evaluation budget within a given batch size. Complete configurations: 8 of 8.

| Method | Algorithm | Metric | Success | Feasible runs | Finite final results | Final median [IQR] | Difference vs. Sobol [95% interval] |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ax | Client:default_generation_strategy | simple_regret | 25/25 | 25 | 25 | 0.132423 [0.0422305, 0.192743] | -1.32766 [-1.48752, -1.15912] (n=25) |
| baybe | Campaign:default_recommender | simple_regret | 25/25 | 25 | 25 | 0.00189203 [0.00100563, 0.123411] | -1.40081 [-1.57189, -1.22445] (n=25) |
| bofire | SoboStrategy | simple_regret | 25/25 | 25 | 25 | 0.131824 [0.0178786, 0.137908] | -1.28602 [-1.47793, -1.08723] (n=25) |
| botorch | qLogEI | simple_regret | 25/25 | 25 | 25 | 0.0164685 [0.00372476, 0.130082] | -1.3768 [-1.54931, -1.20247] (n=25) |
| optuna | TPESampler | simple_regret | 25/25 | 25 | 25 | 0.242363 [0.179926, 0.345805] | -1.11908 [-1.3334, -0.891247] (n=25) |
| random | random | simple_regret | 25/25 | 25 | 25 | 1.76213 [1.56582, 1.83458] | 0.21403 [0.0575907, 0.37501] (n=25) |
| robotorchan | Study:qLogEI | simple_regret | 25/25 | 25 | 25 | 0.130981 [0.0171776, 0.135889] | -1.29477 [-1.49138, -1.09936] (n=25) |
| sobol | sobol | simple_regret | 25/25 | 25 | 25 | 1.54951 [1.24615, 1.83747] | Reference |

#### hartmann6, q=4

A six-dimensional continuous objective. Each configuration uses the same evaluation budget within a given batch size. Complete configurations: 5 of 5.

| Method | Algorithm | Metric | Success | Feasible runs | Finite final results | Final median [IQR] | Difference vs. Sobol [95% interval] |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ax | Client:default_generation_strategy | simple_regret | 25/25 | 25 | 25 | 0.0533186 [0.0133358, 0.188156] | -1.37203 [-1.54867, -1.19056] (n=25) |
| baybe | Campaign:default_recommender | simple_regret | 25/25 | 25 | 25 | 0.00392502 [0.00131434, 0.132051] | -1.39297 [-1.56718, -1.21368] (n=25) |
| botorch | qLogEI | simple_regret | 25/25 | 25 | 25 | 0.16007 [0.116332, 0.278957] | -1.24872 [-1.43475, -1.06063] (n=25) |
| robotorchan | Study:qLogEI | simple_regret | 25/25 | 25 | 25 | 0.210004 [0.130415, 0.322745] | -1.22428 [-1.39145, -1.05748] (n=25) |
| sobol | sobol | simple_regret | 25/25 | 25 | 25 | 1.54951 [1.24615, 1.83747] | Reference |

#### mixed_quadratic, q=1

The search space combines continuous and discrete variables. Complete configurations: 8 of 8.

| Method | Algorithm | Metric | Success | Feasible runs | Finite final results | Final median [IQR] | Difference vs. Sobol [95% interval] |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ax | Client:default_generation_strategy | simple_regret | 25/25 | 25 | 25 | 0.000167513 [2.64875e-05, 0.000644406] | -0.00483941 [-0.0075135, -0.00250959] (n=25) |
| baybe | Campaign:default_recommender | simple_regret | 25/25 | 25 | 25 | 6.16882e-07 [7.92769e-09, 1.25029e-06] | -0.00537387 [-0.00804636, -0.00303471] (n=25) |
| bofire | SoboStrategy | simple_regret | 25/25 | 25 | 25 | 1.05546e-07 [1.33381e-08, 3.21266e-07] | -0.00537524 [-0.00804726, -0.0030368] (n=25) |
| botorch | qLogEI | simple_regret | 25/25 | 25 | 25 | 2.42819e-07 [9.36996e-09, 5.06035e-06] | -0.00537228 [-0.00804599, -0.00303297] (n=25) |
| optuna | TPESampler | simple_regret | 25/25 | 25 | 25 | 8.10013e-06 [1.03479e-06, 1.5367e-05] | -0.00536301 [-0.00803786, -0.00302057] (n=25) |
| random | random | simple_regret | 25/25 | 25 | 25 | 0.000731237 [0.000260181, 0.00409394] | -6.04497e-05 [-0.00419881, 0.00459505] (n=25) |
| robotorchan | qLogEI | simple_regret | 25/25 | 25 | 25 | 2.42819e-07 [9.36996e-09, 5.06035e-06] | -0.00537228 [-0.00804599, -0.00303297] (n=25) |
| sobol | sobol | simple_regret | 25/25 | 25 | 25 | 0.00279775 [0.000516481, 0.00818499] | Reference |

#### noisy_quadratic, q=1

Additive observation noise. The optimizer sees the noisy response, and regret uses the latent objective. Complete configurations: 6 of 6.

| Method | Algorithm | Metric | Success | Feasible runs | Finite final results | Final median [IQR] | Difference vs. Sobol [95% interval] |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ax | Client:default_generation_strategy | simple_regret | 25/25 | 25 | 25 | 0.000306727 [9.29759e-05, 0.000382295] | -0.00340742 [-0.00521134, -0.00136635] (n=25) |
| botorch | qLogNEI | simple_regret | 25/25 | 25 | 25 | 0.000564267 [0.000286457, 0.00110604] | -0.00331723 [-0.00488918, -0.00181275] (n=25) |
| optuna | TPESampler | simple_regret | 25/25 | 25 | 25 | 0.00185156 [0.000789954, 0.00252242] | -0.00234325 [-0.00393831, -0.000806923] (n=25) |
| random | random | simple_regret | 25/25 | 25 | 25 | 0.00240884 [0.00121126, 0.00709615] | 0.000639189 [-0.00200681, 0.00357181] (n=25) |
| robotorchan | qLogNEI | simple_regret | 25/25 | 25 | 25 | 0.000564267 [0.000286457, 0.00110604] | -0.00331723 [-0.00488918, -0.00181275] (n=25) |
| sobol | sobol | simple_regret | 25/25 | 25 | 25 | 0.00271465 [0.00178784, 0.00757587] | Reference |

### Mixed Quadratic: discovering the optimal discrete pair

The fixture minimizes a category-dependent quadratic with one continuous coordinate in [0, 1], one integer in {0, 1, 2, 3, 4}, and one categorical label in {0, 1, 2}. The optimum is (0.8, 2, 1), with objective value zero. The [discovery table](mixed-discovery.csv) counts runs that evaluated the discrete pair (integer 2, category 1) during the common initial design and during the subsequent 48 proposals. For runs that proposed the pair, it reports when it first appeared and how close the best corresponding continuous coordinate was to 0.8.

| Library | Successful runs | Pair in initial design | Pair in later proposals | Found after missing from initial design | Median first proposal with pair | Median closest continuous error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ax | 25 | 15 | 25 | 10 | 2 | 0.0129427 |
| baybe | 25 | 15 | 25 | 10 | 1 | 0.000785418 |
| bofire | 25 | 15 | 25 | 10 | 1 | 0.000324879 |
| botorch | 25 | 15 | 25 | 10 | 1 | 0.000492766 |
| optuna | 25 | 15 | 25 | 10 | 3 | 0.00284607 |
| random | 25 | 15 | 25 | 10 | 3 | 0.0330661 |
| robotorchan | 25 | 15 | 25 | 10 | 1 | 0.000492766 |
| sobol | 25 | 15 | 25 | 10 | 4 | 0.0528937 |

These diagnostics validate the bounds, the discrete variable levels, the evaluation count and the observed objective at every recorded point. The two medians are conditional on proposing the discrete pair. Read each method with its successful-run count.

The [Mode A coordinate check](mixed-coordinate-parity.csv) compares robotorchan and BoTorch under their configured Mixed GP paths. Across 25 matched seeds, 1,200 of 1,200 proposed coordinates and 25 of 25 regret curves agree exactly.

### Constraint feasibility after the shared initial design

The annulus objective is squared radius, with a minimum of 0.25 on the feasible annulus between radii 0.5 and 1.0. A candidate is feasible when all recorded slacks are nonnegative. The [feasibility table](feasibility.csv) reports whether at least one feasible point appeared during initialization and whether at least one appeared among the subsequent proposals. A recovered run starts with zero feasible points and finds one among the subsequent proposals. Violation rates below use only the proposal stage. Partial conditions are available in the CSV with their successful sample counts.

| Problem | Library | Complete runs | Initially feasible | Feasible after initialization | Recovered | Median proposal violation |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| c2_dtlz2 | botorch | 25 | 12 | 25 | 13 | 33.3% |
| c2_dtlz2 | robotorchan | 25 | 12 | 25 | 13 | 33.3% |
| c2_dtlz2 | sobol | 25 | 12 | 24 | 12 | 93.3% |
| constrained_annulus | ax | 25 | 25 | 25 | 0 | 70.0% |
| constrained_annulus | bofire | 25 | 25 | 15 | 0 | 97.5% |
| constrained_annulus | botorch | 25 | 25 | 25 | 0 | 87.5% |
| constrained_annulus | optuna | 25 | 25 | 25 | 0 | 40.0% |
| constrained_annulus | robotorchan | 25 | 25 | 25 | 0 | 87.5% |
| constrained_annulus | sobol | 25 | 25 | 25 | 0 | 37.5% |

### Completed Hartmann6 batch observations

The q=4 data contain 12 initial observations followed by 13 complete four-point batches. The evaluation budget is 64 observations for both q=1 and q=4. The generation method describes the adapter path and the recorded batch sizes measure the evaluation loop.

| Method | Successful recorded runs | Generation method | Verified batches per run |
| --- | ---: | --- | ---: |
| ax | 25/25 | multiple_trials | 13 |
| baybe | 25/25 | library_batch | 13 |
| botorch | 25/25 | joint_acquisition | 13 |
| robotorchan | 25/25 | joint_acquisition | 13 |
| sobol | 25/25 | independent | 13 |

### Hartmann6 learning curves by batch size

Each panel shares the same axes. The x-axis counts completed evaluations and uses the actual points at which a complete batch was observed. Lines show the median and shading marks the interquartile range. Dashed lines use fewer than 25 successful seeds.

![Hartmann6 Mode A learning curves for q=1 and q=4](../../optimization-results/figures/hartmann6-batch-comparison.png)

### Additional paired comparisons

The [paired diagnostics](paired-diagnostics.csv) compare final regret and proposal violation fractions. In each row the difference is the method minus the reference. For violation fractions, differences are shown as percentage points. The 95% percentile intervals use 10,000 seed-level paired bootstrap resamples. These are descriptive, individual intervals. Read each row with its matched-seed count. The Hartmann6 q=4 versus q=1 comparisons hold the library, initial design and evaluation budget fixed. They compare each adapter's configured generation path at the two batch sizes.

| Problem | q | Metric | Method | Reference | Reference q | Matched seeds | Mean difference [95% interval] |
| --- | ---: | --- | --- | --- | ---: | ---: | --- |
| hartmann6 | 4 | Simple Regret | robotorchan | botorch | 4 | 25 | +0.024438 [-0.053096, +0.10377] |
| constrained_annulus | 1 | Proposal violation | robotorchan | sobol | 1 | 25 | +47.1 pp [+43.8 pp, +50.3 pp] |
| constrained_annulus | 1 | Proposal violation | botorch | sobol | 1 | 25 | +47.1 pp [+43.8 pp, +50.3 pp] |
| constrained_annulus | 1 | Proposal violation | ax | sobol | 1 | 25 | +28.5 pp [+23.1 pp, +33.3 pp] |
| constrained_annulus | 1 | Proposal violation | optuna | sobol | 1 | 25 | +0.3 pp [-3.5 pp, +3.9 pp] |
| constrained_annulus | 1 | Proposal violation | bofire | sobol | 1 | 25 | +58.6 pp [+55.9 pp, +61.1 pp] |
| hartmann6 | 4 | Simple Regret | robotorchan | robotorchan | 1 | 25 | +0.070495 [-0.053923, +0.16952] |
| hartmann6 | 4 | Simple Regret | botorch | botorch | 1 | 25 | +0.12809 [+0.076791, +0.18596] |
| hartmann6 | 4 | Simple Regret | ax | ax | 1 | 25 | -0.044367 [-0.089625, -0.0051065] |
| hartmann6 | 4 | Simple Regret | baybe | baybe | 1 | 25 | +0.0078403 [+0.0012278, +0.01922] |
| hartmann6 | 4 | Simple Regret | sobol | sobol | 1 | 25 | +0 [+0, +0] |

To regenerate this CSV, run the bundled phase4_diagnostics.py on the campaign results.jsonl in the pinned analysis environment.

### Hypervolume scale

Branin–Currin maximizes negative Branin and Currin against the fixed reference point (-310, -1). C2-DTLZ2 minimizes both objectives against the fixed reference point (1.1, 1.1) in minimization orientation. Hypervolume is computed from the feasible set using latent objective values. Values for the two problems use different scales.

### Worker timeouts

The [timeout ledger](worker-timeouts.csv) records worker attempts (n=24) stopped at the 1,800-second per-seed limit before the runner wrote a result. Seeds with a documented timeout account for 24 of the 24 seeds without a benchmark record. The ledger gives the measured duration and indicates whether a result was recovered for that seed. A timeout without a result has no Hypervolume or feasibility value.

The continuation queue allows up to nine simultaneous single-threaded CPU workers. Elapsed time reflects that execution setup and the pinned adapter settings.

| Problem | Mode | Method | Seeds without a result | Documented timeouts |
| --- | --- | --- | ---: | ---: |
| branin_currin | A | bofire | 24 | 24 |

The planned campaign has reached an outcome for every seed. Quality estimates use successful benchmark records. A configuration with no successful trials has an observed completion rate and no quality estimate.

BoFire on Branin–Currin completed 1 of 25 scheduled seeds (4%). The completed seed (123) has 72 evaluations and final Hypervolume 4535.44. Its paired difference from Sobol is reported as a single observation. The other 24 seeds reached the 30-minute worker limit.

### Recorded trial failures

The [failure ledger](failures.csv) records the stopping evaluation, error and feasibility counts for each failed trial. Failures contribute to recorded trial and failure counts. Quality summaries and paired quality comparisons use successful trials with the required metric.

| Problem | Method | Mode | Seed | Stage | Completed / budget | Feasible initial | Feasible proposals | Error |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| c2_dtlz2 | ax | A | 108 | candidate_error | 24/72 | 2 | 1 | ValueError: Either `ref_point` or `objective_thresholds` must be provided. |
| c2_dtlz2 | ax | A | 109 | candidate_error | 24/72 | 1 | 2 | ValueError: Either `ref_point` or `objective_thresholds` must be provided. |

The pinned Ax adapter passes the two objectives and outcome constraints to the default generation strategy. It leaves objective thresholds to Ax. For the threshold failures above, the benchmark's own constraint check recorded feasible evaluations. The reported failure is in Ax candidate generation while using the default threshold handling.

### Hypervolume gain and feasible Pareto fronts

The [Pareto diagnostics](pareto-diagnostics.csv) recompute every hypervolume curve from the saved latent objective vectors, objective directions, reference point and feasibility mask. The sweep checks all saved curve values. The final feasible Pareto front counts unique nondominated objective vectors among all evaluated points, including the shared initial design. The gain column is the median of each seed's final hypervolume minus its initial hypervolume. Read incomplete comparisons with their seed counts.

| Problem | Method | Successful seeds | Median initial HV | Median final HV | Median HV gain | Median feasible Pareto points | Median feasible proposals | Runs with zero final HV |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| branin_currin | ax | 25 | 4237.22 | 4529.94 | 288.451 | 48 | 60 | 0 |
| branin_currin | baybe | 25 | 4237.22 | 4534.9 | 297.723 | 31 | 60 | 0 |
| branin_currin | bofire | 1 | 4381.74 | 4535.44 | 153.7 | 38 | 60 | 0 |
| branin_currin | botorch | 25 | 4237.22 | 4534.86 | 297.342 | 38 | 60 | 0 |
| branin_currin | optuna | 25 | 4237.22 | 4516.02 | 242.974 | 20 | 60 | 0 |
| branin_currin | robotorchan | 25 | 4237.22 | 4534.86 | 297.342 | 38 | 60 | 0 |
| branin_currin | sobol | 25 | 4237.22 | 4497.08 | 230.358 | 9 | 60 | 0 |
| c2_dtlz2 | ax | 23 | 0 | 0.203754 | 0.196178 | 17 | 38 | 0 |
| c2_dtlz2 | botorch | 25 | 0 | 0.375249 | 0.356521 | 17 | 40 | 0 |
| c2_dtlz2 | robotorchan | 25 | 0 | 0.375249 | 0.356521 | 17 | 40 | 0 |
| c2_dtlz2 | sobol | 25 | 0 | 0.134532 | 0.101739 | 4 | 4 | 1 |

The figure traces the observed feasible nondominated points for the fixed example seed 100. The axes retain each problem's original objective directions. Overlapping fronts can hide a curve. Use the 25-seed targets and the reported sample counts when interpreting performance.

![Observed feasible Pareto fronts for Branin–Currin and C2-DTLZ2](../../optimization-results/figures/pareto-fronts-seed-100.png)

#### Mode A final Hypervolume versus Sobol

Each comparison uses the intersection of successful seed IDs. This also pairs the initial observations, so the final hypervolume difference equals the difference in hypervolume gain from initialization. Rows below 25 pairs summarize a subset of seeds. The summary table gives the failed and missing trial counts. The 95% intervals are seed-level paired bootstrap intervals.

| Problem | Method | Matched seeds | Mean final HV difference [95% interval] |
| --- | --- | ---: | ---: |
| branin_currin | ax | 25/25 | +38.6921 [+31.2048, +46.7053] |
| branin_currin | baybe | 25/25 | +45.6554 [+38.5934, +53.2801] |
| branin_currin | bofire | 1/25 | +52.3274 — |
| branin_currin | botorch | 25/25 | +44.1928 [+36.4443, +52.3631] |
| branin_currin | optuna | 25/25 | +23.0544 [+14.755, +31.338] |
| branin_currin | robotorchan | 25/25 | +44.1928 [+36.4443, +52.3631] |
| c2_dtlz2 | ax | 23/25 | +0.116073 [+0.0780607, +0.155039] |
| c2_dtlz2 | botorch | 25/25 | +0.243551 [+0.226507, +0.262459] |
| c2_dtlz2 | robotorchan | 25/25 | +0.243551 [+0.226507, +0.262459] |

The plot shows the same means and intervals, with an open marker for comparisons based on fewer than 25 matched seeds. The two problems use their own Hypervolume scales.

![Paired final Hypervolume differences from Sobol](../../optimization-results/figures/paired-final-hypervolume.png)

### Matched and best-practice configurations

On Branin, the matched robotorchan and BoTorch qLogEI runs returned exactly the same 1,000 proposed points across all 25 seed pairs. The comparison uses candidate coordinates and objective values.

| Problem | Mode | Method | Reference | Metric | Pairs | Mean difference [95% interval] |
| --- | --- | --- | --- | --- | --- | --- |
| branin | B | robotorchan | botorch | simple_regret | 25 | 0 [0, 0] |
| branin | C | optuna-gp | optuna | simple_regret | 25 | -0.45973 [-0.64245, -0.29971] |
| branin_currin | B | robotorchan | botorch | hypervolume | 25 | 0 [0, 0] |
| branin_currin | C | optuna-gp | optuna | hypervolume | 25 | 23.606 [18.428, 29.621] |
| constrained_annulus | C | optuna-gp | optuna | simple_regret | 25 | -0.012595 [-0.016871, -0.0084949] |
| hartmann6 | B | robotorchan | botorch | simple_regret | 25 | 0 [0, 0] |
| hartmann6 | C | optuna-gp | optuna | simple_regret | 25 | -0.253 [-0.43154, -0.12199] |
| noisy_quadratic | B | robotorchan | botorch | simple_regret | 25 | 0 [0, 0] |

### Optuna sampler learning curves

Each panel compares the two samplers using the corresponding problem and fixed evaluation budget. The bands show the interquartile range and the labels show successful seed counts. Dashed lines indicate that some trial records are pending.

![Optuna TPE and GPSampler learning curves](../../optimization-results/figures/optuna-sampler-learning-curves.png)

### Candidate coordinate agreement in Mode B

The table uses seed pairs with two successful runs. Agreement is measured on proposals after the initial observations.

| Problem | Seed pairs | Exact trajectories | Matching proposals within tolerance | Max absolute difference | Exact metric curves |
| --- | ---: | ---: | ---: | ---: | ---: |
| branin | 25/25 | 25/25 | 1000/1000 | 0 | 25/25 |
| hartmann6 | 25/25 | 25/25 | 1300/1300 | 0 | 25/25 |
| noisy_quadratic | 25/25 | 25/25 | 1000/1000 | 0 | 25/25 |
| branin_currin | 25/25 | 25/25 | 1500/1500 | 0 | 25/25 |

The coordinate tolerance uses relative 1e-7 and absolute 1e-9. Metric agreement uses every saved regret or hypervolume value. Acquisition function values are outside the recorded trajectory data.

### Learning curves

- [branin-q1-n8-b48-A](../../optimization-results/figures/branin-q1-n8-b48-A.png)
- [branin-q1-n8-b48-B](../../optimization-results/figures/branin-q1-n8-b48-B.png)
- [branin-q1-n8-b48-C](../../optimization-results/figures/branin-q1-n8-b48-C.png)
- [branin_currin-q1-n12-b72-A](../../optimization-results/figures/branin_currin-q1-n12-b72-A.png)
- [branin_currin-q1-n12-b72-B](../../optimization-results/figures/branin_currin-q1-n12-b72-B.png)
- [branin_currin-q1-n12-b72-C](../../optimization-results/figures/branin_currin-q1-n12-b72-C.png)
- [c2_dtlz2-q1-n12-b72-A](../../optimization-results/figures/c2_dtlz2-q1-n12-b72-A.png)
- [categorical_switch-q1-n8-b48-A](../../optimization-results/figures/categorical_switch-q1-n8-b48-A.png)
- [constrained_annulus-q1-n8-b48-A](../../optimization-results/figures/constrained_annulus-q1-n8-b48-A.png)
- [constrained_annulus-q1-n8-b48-C](../../optimization-results/figures/constrained_annulus-q1-n8-b48-C.png)
- [hartmann6-q1-n12-b64-A](../../optimization-results/figures/hartmann6-q1-n12-b64-A.png)
- [hartmann6-q1-n12-b64-B](../../optimization-results/figures/hartmann6-q1-n12-b64-B.png)
- [hartmann6-q1-n12-b64-C](../../optimization-results/figures/hartmann6-q1-n12-b64-C.png)
- [hartmann6-q4-n12-b64-A](../../optimization-results/figures/hartmann6-q4-n12-b64-A.png)
- [mixed_quadratic-q1-n12-b60-A](../../optimization-results/figures/mixed_quadratic-q1-n12-b60-A.png)
- [noisy_quadratic-q1-n8-b48-A](../../optimization-results/figures/noisy_quadratic-q1-n8-b48-A.png)
- [noisy_quadratic-q1-n8-b48-B](../../optimization-results/figures/noisy_quadratic-q1-n8-b48-B.png)

## Reproduction and interpretation

For Branin–Currin, the pinned adapter selects the same GP and qLogNEHVI settings in Mode A and Mode B for each of robotorchan and BoTorch. The mode is a report label for these two library configurations. All 19 independently executed A/B pairs (11 for robotorchan and 8 for BoTorch) agreed on initial observations, subsequent observations, and every hypervolume value. The outstanding A slots use measured B results from the same library and seed. The [reuse table](reused-results.csv) identifies each source by its canonical JSON SHA-256 and the raw JSONL labels the copied rows. Reused rows carry their source timing and do not count as independent measurements.

The runs used [b72f9e4](https://github.com/tanakakao/robotorchan/commit/b72f9e49381d5d7f36c1a1a34a55e88f29c243dc), the pinned Linux x86-64 Python 3.12 lock, CPU float64, one thread per worker and seeds 100–124. The lock pins BoTorch 0.18.1, Ax 1.3.1, Optuna 5.1.0, BayBE 0.15.2 and BoFire 0.5.0. The analyzer checks initial-observation fingerprints within each problem, evaluation budget, batch size and seed. The reference is Sobol in Mode A, BoTorch in Mode B and Optuna TPE in Mode C. The 95% intervals use 10,000 paired bootstrap resamples at the seed level. Differences favor the candidate below zero for regret and above zero for hypervolume.

For noisy problems, regret uses latent objective values. For constrained problems, the paired regret statistic uses seeds with a feasible point in both runs. Use the feasibility and failed or missing counts in the summary when interpreting these comparisons. The intervals are reported individually without a multiple-comparison adjustment.

The quality campaign recorded its wall times under concurrent load. See the separate Branin timing subset below.

Specialist adapter cases listed in the [protocol](../../README.md) are outside the 69 configurations. See the protocol for the campaign and analysis commands.

### Reading the result files

Start with the manifest to identify the problem, initial design size, batch size, total evaluation budget and seed range. Within each contract, the initial data fingerprint covers the coordinates, observed objectives, constraint observations and costs. Each method receives the same initial observations for that seed.

Each row of `summary.csv` describes one library and configuration. `successes` counts completed loops, `missing_runs` counts schedule entries with no result record, and `finite_final_runs` counts completed runs with a usable final metric. The violation fraction includes the initial observations. The constrained regret statistic uses feasible observations, and its paired interval requires finite final metrics for both methods.

Read `curves.csv` and the plots at the completed-evaluation count on the horizontal axis. For batch methods a new curve observation appears after the full batch is evaluated. Bands contain the middle half of available seed results at that count. A curve for an incomplete configuration may change after the remaining trials finish.

### Branin candidate generation and loop wall time

The timing subset contains 5 complete seed blocks (100, 101, 102, 103, 104). Each block reruns the same Branin 48-evaluation contract for the four methods in randomized order. The timing worker runs one fresh process at a time with one numerical thread and pins each process to logical CPU 0. The quality-evaluation workers are pinned to logical CPUs 1–8. The host exposes an INTEL(R) XEON(R) PLATINUM 8573C processor. Shared host caches and load can still affect the result.

| Mode | Method | Seed blocks | Candidate wall (s) | Update wall (s) | Loop wall (s) | Process wall (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | ax | 5 | 38.189 | 1.379 | 41.908 | 51.576 |
| A | optuna | 5 | 0.130 | 0.011 | 0.243 | 9.137 |
| B | botorch | 5 | 16.190 | 0.003 | 16.227 | 25.390 |
| B | robotorchan | 5 | 17.087 | 0.003 | 17.113 | 26.165 |

The median seed-paired loop-time difference for matched robotorchan minus BoTorch was -0.159 s. The observed differences ranged from -2.646 s to +5.499 s. The Mode A timings compare the adapters' standard settings, which use different algorithms.

All values are medians over the complete seed blocks. Candidate wall is the sum of the ask calls. Fit time is part of candidate or update time depending on the adapter. Loop wall includes initialization, evaluation and metrics. Process wall additionally includes starting Python, imports and saving the trial. The subset gives a descriptive timing comparison for Branin under this configuration and host.

The [trial timing CSV](timing-trials.csv) records each measurement. The [timing manifest](timing-manifest.json) lists the seed blocks, randomization seed, requested affinity and selected cases. To reproduce a trial, pass the selected one-cell JSON and seed to the pinned run.py with the standard profile. Use an otherwise idle logical CPU, set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1, and time the command from process launch to exit.

### Resume the pending seeds

The raw checkpoint bundle includes the run records, expected manifest, and pending seed list. From its extracted directory, use the pinned environment and benchmark checkout to preview the remaining work.

```sh
python reproduce/resume_phase4.py /path/to/checkpoint.zip   --checkout /path/to/pinned-checkout --output-dir resumed --dry-run
```

Omit the dry-run flag to launch the selected trials. Use repeated problem, library, mode, or seed flags to select subsets. The default limit is 1,800 seconds per seed. Add `--retry-timeouts` to include seeds that previously reached the limit. Each result file contains one trial; use the worker exit records to identify errors or solver timeouts before aggregation. Pass the previous results and the new complete results to the analysis script with the same manifest. Each cell and seed should appear once.
