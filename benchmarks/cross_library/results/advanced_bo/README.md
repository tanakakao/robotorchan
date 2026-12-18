# Advanced BO comparisons

The table maps the planned methods to measured comparisons and external
references. Each measured result applies to the stated synthetic fixture,
budget, seed set, and implementation. For original implementations with only
a method reference, a numerical head-to-head remains outside this campaign.

| Planned area | Executed comparison | Reference and scope |
| --- | --- | --- |
| High-dimensional BO | Ackley 20D and sparse sphere 50D with global and local Thompson sampling | [High-dimensional model theory](../../../../docs/theory/21_advanced_high_dimensional_models.md) covers sparse priors and embeddings. The [SAASBO paper](https://proceedings.mlr.press/v161/eriksson21a.html) illustrates sparsity in the model prior. The measured trust-region policies instead restrict the local search domain. |
| TuRBO-1 / TuRBO-m | Global BoTorch Thompson sampling, robotorchan TuRBO-1 and TuRBO-3, and Sobol | Original TuRBO code and the BoTorch tutorial are methodology references. The campaign uses a common 36-evaluation budget and the repository's region allocation and restart rules. |
| Multi-Fidelity | Target-only policies and MFKG on two costed fidelity fixtures | Public BoTorch MFKG and mixed optimization are exercised with two discrete fidelities. |
| Cost-aware | Uniform and known-cost weighting of the same MFKG reward | Costs are known and deterministic. Both policies reserve funds for terminal target evaluation. |
| Safe BO | Mean versus confidence filtering and safety-uncertainty expansion, q=1 and q=2 | [SafeOpt](https://proceedings.mlr.press/v37/sui15.html) uses reachability and expander reasoning. The measured finite-pool filters use predicted bounds and report actual synthetic violations. |
| Preference BO | BoTorch and robotorchan analytic EUBO plus random pairs | [Preferential BO](https://proceedings.mlr.press/v70/gonzalez17a.html) motivates optimization from pair feedback. This campaign uses noise-free pair judgments and the public pairwise GP/EUBO path. |
| Transfer BO | Target-only EI, fixed-weight TAF, and RGPE in aligned and misaligned source scenarios | RGPE rankings and TAF improvement weights are exercised on one source and a sequential budget. |
| Combinatorial BO | BOCS and COMBO variants against discrete baselines | The [combinatorial BO theory](../../../../docs/theory/27_combinatorial_bayesian_optimization.md) relates the quadratic and graph-diffusion surrogates to the original papers. The measured policies use the local surrogate and search recipes. |
| Causal BO | Single-set GP-BO, random interventions, set-wise CBO, and GP-SCM | [Aglietti et al.](https://proceedings.mlr.press/v108/aglietti20a) provides the intervention-selection reference. The fixture supplies a known DAG and identical initial interventions. |
| Contextual BO | robotorchan and BoTorch fixed-context LogEI versus context-blind LogEI | The context is known before each proposal, and the optimum varies with it. |
| Decoupled BO | Coupled and decoupled Sobol and EPIG policies at a common cost cap | [Hypervolume KG](https://proceedings.mlr.press/v202/daulton23a.html) directly values multi-objective recommendations after partial observations. EPIG instead values predictive information. The experiment scores both sampling policies by oracle hypervolume at their recommendations. |
| Robust BO | Nominal and input-perturbed qSimpleRegret | The [BoTorch input-perturbation tutorial](https://botorch.org/docs/v0.15.0/tutorials/risk_averse_bo_with_input_perturbations) informs the construction. The experiment uses expected deployment reward over seven offsets. |
| Lookahead BO | LogEI, public BoTorch qKG, and a two-evaluation one-shot tree | [Jiang et al.](https://proceedings.neurips.cc/paper_files/paper/2020/hash/d1d5923fc822531bbfd9d87d4760914b-Abstract.html) provides the tree construction. The experiment uses a short horizon and small fantasy counts. |
| PFN-based BO (reference) | Theory comparison | [PFNs4BO](https://proceedings.mlr.press/v202/muller23a.html) approximates posterior prediction by in-context inference with a pretrained network. The measured campaigns fit GP hyperparameters per trial. A shared PFN model, prior, and experiment protocol were outside this campaign. |

## High-dimensional trust-region campaign

This campaign compares batch Thompson sampling over the whole domain, the
robotorchan TuRBO-1 strategy, and the robotorchan multi-region state with
three regions (TuRBO-3). Sobol provides a model-free baseline.

| Problem | Design space | Objective |
| --- | --- | --- |
| Ackley | 20 dimensions, each in [−5, 10] | Ackley, optimum 0 |
| Sparse sphere | 50 dimensions, each in [0, 1] | robotorchan benchmark with four active coordinates, optimum 0 |

The optimization API uses unit-cube coordinates. Ackley is evaluated on the
stated original domain using BoTorch's synthetic test function. Both minimization
objectives are negated for the maximizing acquisition policies. Regret is
reported in the original minimization units. The numerical scales are
problem-specific.

### Matched protocol

- For each problem and seed, all methods begin with the same 12 scrambled
  Sobol evaluations. Six additional batches of four bring each budget to
  36 objective evaluations.
- Global TS fits a BoTorch `SingleTaskGP` to all observations. Public
  `MaxPosteriorSampling` selects four points without replacement from a
  scrambled Sobol pool of 96 points.
- TuRBO-1 uses the same GP recipe plus the robotorchan public trust-region
  strategy. TuRBO-3 starts with three disjoint four-point partitions of the
  shared initial design, fits the same GP recipe per region, and uses
  32 candidates per region. Regional Thompson sampling assigns the four
  evaluations without fixed quotas.
- The Sobol baseline continues its initial scrambled sequence. A regional
  restart can reuse its original observations without adding objective
  evaluations. TuRBO-1 can restart from a seeded center using its existing GP data.
- The recorded time is fit plus proposal wall time, excluding objective
  evaluation, state updates and process overhead. Seven single-threaded CPU
  workers shared the host, so times are descriptive.
- The analyzer checks unique trial keys, budget, equal initial designs,
  incumbent values and batch allocation totals. Final differences use
  10,000 seed-paired bootstrap resamples over matching successful seeds.
  A negative regret difference favors the method against Global TS.

The [BoTorch TuRBO tutorial](https://botorch.org/docs/v0.16.0/tutorials/turbo_1/)
and [Eriksson et al. (2019)](https://proceedings.neurips.cc/paper/2019/file/6c990b7aca7bc7058f5e98ea909e924b-Paper.pdf)
are methodological references. This campaign uses its own small-budget protocol
and robotorchan's current strategy behavior. The upstream tutorial policy and
[original implementation](https://github.com/uber-research/TuRBO) have no run
records in this campaign.

### Results and reproduction

All 200 runs completed 36 evaluations across 25 seeds. The first two batches
reproduced the pilot's recorded observations and regional diagnostics for seed
100 across all eight problem-method combinations.

| Problem | Sobol | Global TS | TuRBO-1 | TuRBO-3 |
| --- | ---: | ---: | ---: | ---: |
| Ackley (20D), median final regret | 11.9967 | 11.5631 | 10.1174 | 10.6048 |
| Sparse sphere (50D), median final regret | 0.06572 | 0.02631 | 0.01467 | 0.03135 |

TuRBO-1 improved on Global TS on both fixtures by the paired mean regret
estimate. TuRBO-3 improved on Ackley under the same comparison. On the sparse
sphere, the TuRBO-3 mean regret difference was −0.00138 with a 95% interval
[−0.00874, +0.00599]. TuRBO-3 assigned evaluations to multiple regions in
51 of 150 Ackley batches and 94 of 150 sparse-sphere batches.

- [Environment, code revision and protocol](turbo/manifest.json)
- [Seed-level incumbent and regional traces](turbo/results.jsonl)
- [Final regret and time summary](turbo/summary.csv)
- [Paired differences from Global TS](turbo/paired.csv)
- [Learning-curve quartiles](turbo/curves.csv)

![Median regret and interquartile bands by objective evaluation](turbo/regret.png)

Use the pinned CPU environment in the [cross-library guide](../../README.md).

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.cross_library.advanced_bo.turbo_comparison --output results/turbo
python -m benchmarks.cross_library.advanced_bo.turbo_comparison_report \
  results/turbo results/turbo-report
```

The trust-region results describe two noise-free continuous problems at a
short budget. Longer runs, alternative high-dimensional methods and upstream
TuRBO reproduction are open.

## Multi-fidelity and evaluation cost

The two registered robotorchan fixtures have a continuous design coordinate
and a fidelity coordinate. The campaign offers fidelities 0.5 and 1.0 at
costs 0.325 and 1.0. Fidelity 1.0 defines the target minimization objective.
The quadratic and oscillatory fixtures each add design-dependent bias at
lower fidelity. Every policy receives the same three Sobol designs
evaluated at both fidelities. These six evaluations cost 3.975.

Each policy has 4.0 units of additional budget and reserves 1.0 upfront for
one final target evaluation. The ledger only allows affordable choices.
After adaptive search, each GP policy maximizes the final fitted posterior
mean at target fidelity and pays to evaluate that recommendation. Sobol
uses its next scrambled point. Best-observed values are computed from
initial and online observations actually evaluated at target fidelity.
Lower-fidelity observations contribute through model fitting.
Costs use integer 1/40 units internally, with unused budget retained.

| Policy | Adaptive query rule |
| --- | --- |
| Target Sobol | Continue the scrambled design at target fidelity |
| Target LogEI | Optimize LogEI at target fidelity with the common multi-fidelity GP |
| Uniform-weight MFKG | Optimize expected gain in target posterior value over affordable fidelities |
| robotorchan cost-aware MFKG | Weight the same gain with the known evaluation-cost model |
| BoTorch cost-aware MFKG | Same acquisition and settings with the direct BoTorch GP constructor and fit |

The acquisition uses four fantasies and the current optimum of the target
posterior mean. The [BoTorch discrete multi-fidelity tutorial](https://botorch.org/docs/next/tutorials/discrete_multi_fidelity_bo)
documents the public mixed optimizer and cost-aware construction used here.
This campaign uses its own fixtures, common initial data and finite budget.

- [Environment and budget contract](multifidelity/manifest.json)
- [Seed-level observations and paid cost](multifidelity/results.jsonl)
- [Final target objective and fidelity counts](multifidelity/summary.csv)
- [Paired differences from target LogEI and uniform-weight MFKG](multifidelity/paired.csv)
- [Online cost checkpoints](multifidelity/cost-curves.csv)

![Median best paid target objective and interquartile bands](multifidelity/cost-curves.png)

The curve retains the last paid target incumbent at each cost cap. Final
comparisons use a shared cap of 4.0 and paired 95% bootstrap intervals.
All policies may leave budget unspent when the remaining amount cannot buy
another eligible fidelity. A lower target objective is better. Overlapping
cost-aware lines can conceal one another when the BO paths agree.

### Observed cost outcomes

All 250 runs completed within budget, including the paid final target
query. The direct BoTorch and robotorchan cost-aware runs matched all 50
problem-seed trajectories outside timing. For each problem, cost-aware
MFKG received 177 low-fidelity and 41 target-fidelity observations across
25 online runs. Its median online cost was 3.95.

| Problem | Target LogEI | Uniform-weight MFKG | Cost-aware MFKG |
| --- | ---: | ---: | ---: |
| Quadratic, median final target value | 0.00000237 | 0.00000274 | 0.00000605 |
| Oscillatory, median final target value | 0.00143 | 0.00834 | 0.000292 |

On the oscillatory fixture, the paired mean difference for cost-aware
minus uniform-weight MFKG was −0.00557 with a 95% interval
[−0.01068, −0.00036]. For the comparison against target LogEI,
the corresponding intervals included zero on both fixtures.

### Reproduce the cost comparison

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.cross_library.advanced_bo.multifidelity_comparison --output results/multifidelity --workers 7
python -m benchmarks.cross_library.advanced_bo.multifidelity_comparison_report \
  results/multifidelity results/multifidelity-report
```

## Safe BO on the synthetic notebook fixture

The objective is `−(x − 0.8)²` on [0, 1]. A point is counted as unsafe
when the synthetic constraint `x − 0.65 + 0.10 sin(8x)` is positive.
The initial observed safe points are 0.05, 0.10 and 0.15. Each run allows
eight further evaluations and compares q=1 and q=2 separately. Per seed
and batch size, all policies search the same seeded 256 Sobol candidates
or joint batches. The two objective-seeking policies share their
acquisition recipe within a batch size.

The posterior-mean baseline filters on the constraint posterior mean.
The confidence filter uses robotorchan's conservative bound with beta=4
before maximizing the objective acquisition. Safe expansion uses the
same conservative filter and prioritizes safety uncertainty. All observed
violations count and enter the next model fit. Empty eligible pools count
as early stops. The benchmark measures observed violations in this
synthetic scenario. The workflow's uncertainty filter supplies no formal
safety guarantee, and the expansion rule has no SafeOpt reachability model.

- [Environment and trial design](safe/manifest.json)
- [Observed objective and constraint values](safe/results.jsonl)
- [Violations, stops and best safe observations](safe/summary.csv)
- [Paired differences from the posterior-mean filter](safe/paired.csv)

The violation fraction uses all newly evaluated points. The final best
safe objective includes the initial incumbent and is summarized for
finished runs. Paired intervals use 10,000 seed-level bootstrap resamples
over common complete runs.

### Observed safety outcomes

All 150 runs completed. The table counts violations among the 200 new
evaluations per method and batch size.

| Policy | Violations, q=1 | Violations, q=2 |
| --- | ---: | ---: |
| Posterior-mean filter | 25/200 | 26/200 |
| Confidence filter | 25/200 | 23/200 |
| Safe expansion | 25/200 | 37/200 |

For q=2, the confidence filter's paired violation-rate difference versus
the posterior-mean filter was −1.5 percentage points, with a 95% interval
from −3.5 to 0.0. The expansion rule's q=2 difference was +5.5 points,
with a 95% interval from +1.5 to +9.0. These estimates are specific to
the fixture and short budget.

### Reproduce the safety comparison

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.cross_library.advanced_bo.safe_bo_comparison --output results/safe --workers 2
python -m benchmarks.cross_library.advanced_bo.safe_bo_comparison_report \
  results/safe results/safe-report
```

## Transfer BO and source mismatch

The target is the quadratic maximization fixture from the repository's
[transfer example](../../../../examples/benchmarks/transfer_bo.py), with optimum
at x=0.75. The aligned source has optimum x=0.70 and the misaligned source has
optimum x=0.05. Each transfer policy fits a source GP to eight historical
evaluations on a fixed grid. Source observations and fit times are recorded
separately from the target budget. All methods receive the same four Sobol
target points per seed and acquire four more target observations.

- Target-only EI fits the same target GP recipe and uses target weight 1.
  Its trajectory serves as the shared control for both source scenarios.
- Fixed-weight TAF assigns 0.5 to each model. Its source contribution is the
  positive improvement of the source posterior mean over the target incumbent.
- RGPE estimates source and target weights from target rankings, using
  independently refitted leave-one-out target models and 64 bootstrap draws.

[Feurer et al.](https://arxiv.org/abs/1802.02219) is the RGPE method reference.
This experiment uses robotorchan's implementation and fixture. The results
cover sequential q=1 optimization with one source. The acquisition uses
analytic EI through the public transfer APIs.

- [Environment and matched protocol](transfer/manifest.json)
- [Seed-level candidates, observations and weights](transfer/results.jsonl)
- [Final simple regret, weight and timing summary](transfer/summary.csv)
- [Seed-paired differences at 6 and 8 target evaluations](transfer/paired.csv)
- [Learning-curve quartiles](transfer/curves.csv)

![Transfer regret by source alignment, with interquartile bands](transfer/regret.png)

All 125 runs completed. The paired final regret differences from target-only
EI were positive for fixed TAF in both scenarios. The average excess regret
was 0.000758 with the aligned source and 0.002907 with the misaligned source.
RGPE with a misaligned source had a final difference of approximately
1.11e−8, with a paired 95% interval including zero. RGPE
with the aligned source had worse final regret than target-only EI in this
short-budget experiment. RGPE assigned the misaligned source weight zero on
the first proposal in all 25 seeds, while its median initial aligned-source
weight was 0.953125. The target is simple and the resulting regret
magnitudes are small.

### Reproduce the transfer comparison

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.cross_library.advanced_bo.transfer_bo_comparison --output results/transfer
python -m benchmarks.cross_library.advanced_bo.sequential_bo_comparison_report \
  results/transfer results/transfer-report
```

## Combinatorial BO in binary domains

The existing [combinatorial benchmark](../../../../examples/combinatorial_bo_benchmark.py)
provides the objective and candidate policies. The objective rewards sparse
bitstrings before jumping to its unique optimum at the all-ones string.
The campaign evaluates 4 and 6 binary dimensions, giving finite spaces of
16 and 64 points. Every method begins with the same four points drawn
without replacement per dimension and seed, then proposes six further
points. The runner verifies binary membership and rejects repeat evaluations.

The policies are Random, Sobol, numeric GP, mixed-variable GP, mixed GA,
Hamming local search, discrete trust region, BOCS and COMBO. Hamming and
discrete trust region reuse the COMBO model's acquisition. BOCS and COMBO
use the repository's implementations. The benchmark compares policy
behavior at this budget and logging includes unsuccessful runs.

- [Environment and protocol](combinatorial/manifest.json)
- [Seed-level candidates and outcomes](combinatorial/results.jsonl)
- [Final regret, optimum discoveries and time](combinatorial/summary.csv)
- [Seed-paired regret differences against Sobol](combinatorial/paired.csv)
- [Learning-curve quartiles](combinatorial/curves.csv)

![Combinatorial regret by domain size](combinatorial/regret.png)

All 450 runs completed. In four dimensions, Sobol and Random each found the
optimum in 16 of 25 seeds, while COMBO found it in 9 of 25. Five seeds started
at the optimum under the shared design. In six dimensions, Sobol found it in
4 of 25 seeds and Random in 3 of 25. Each model-based policy retained just
the one optimum already present in the shared initial design. COMBO still
achieved a median final regret of 2, compared with 3 for Sobol. Its seed-paired
mean difference from Sobol was −0.40 with a 95% bootstrap interval of
[−0.76, 0.04]. For this fixture, reaching the isolated optimum and improving
the typical incumbent give different pictures of the same search behavior.

The separate one-seed pilot reproduced all candidate sequences, objectives
and regrets in its corresponding full-run records. The transfer pilot also
reproduced model weights. Elapsed times varied between runs.

### Reproduce the combinatorial comparison

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.cross_library.advanced_bo.combinatorial_comparison --output results/combinatorial --workers 7
python -m benchmarks.cross_library.advanced_bo.sequential_bo_comparison_report \
  results/combinatorial results/combinatorial-report
```

## Preference BO with pairwise feedback

The [preference example](../../../../examples/preference_eubo_benchmark.py)
provides the one-dimensional utility and deterministic preference oracle.
Each seed starts with two matched comparisons over four Sobol-generated
alternatives and adds four comparisons. The budget counts pair judgments.
Both EUBO variants use a pairwise GP, Laplace MLL fitting, and BoTorch's
analytic EUBO with the same optimizer settings. The robotorchan variant fits
its public `PairwiseGP` wrapper. The random-pair policy uses the same wrapper
after every update so it can also recommend a point and predict preferences.

The recommendation maximizes the posterior mean on a 257-point grid.
Recommendation regret is its true utility gap from the continuous optimum,
which follows by differentiating the example's utility. The learner receives
only pair labels during fitting and candidate selection. Preference accuracy
uses 64 paired test alternatives from a separately scrambled Sobol sequence
and compares the order of posterior means with the true order. The reported
curves start at two comparisons. Recommendation regret can increase when a
new label changes the recommended point.
Each preference fit seeds both the PyTorch and NumPy random generators.

## Contextual BO with an exogenous context

The [contextual Study benchmark](../../../advanced_bo/contextual/contextual_study.py) provides the
objective `1 - (x - context)^2`. Per seed, all methods get four matched
initial observations and the same sequence of six exogenous contexts. They
all use a SingleTaskGP and LogEI with the highest observed reward as the
improvement threshold. The two context-aware variants model both coordinates.
They use either robotorchan's `ContextualOptimizer` or BoTorch
`optimize_acqf` with a fixed context feature. The blind control fits and
optimizes on the decision coordinate alone.

Cumulative online regret sums the loss relative to the context-specific
optimum over the six new evaluations. After the last evaluation, each GP is
refitted and recommends grid decisions using its posterior mean. Held-out
policy regret averages the resulting squared errors across 19 equally
spaced contexts from 0.05 to 0.95, with one fixed recommendation for the
blind control. This measures recommendation quality separately from the cost
of exploratory proposals during training.

## Preference and contextual BO results

- [Environment and protocol](preference-contextual/manifest.json)
- [Seed-level comparisons, recommendations and outcomes](preference-contextual/results.jsonl)
- [Final metrics and model fit plus proposal time](preference-contextual/summary.csv)
- [Seed-paired differences and 95% bootstrap intervals](preference-contextual/paired.csv)
- [Learning-curve quartiles](preference-contextual/curves.csv)

![Preference and contextual BO learning curves](preference-contextual/learning_curves.png)

Paired differences use seed intersections for each comparison. Failure
records retain the error type, message, and any completed checkpoints.
Summary medians and curve quartiles use completed trials, and the summary
also reports planned and completed counts.

| Final metric | Control median | robotorchan median | Paired mean difference and 95% interval |
| --- | ---: | ---: | --- |
| Preference recommendation regret | 0.822 | 0.739 | −0.034 [−0.277, 0.216] |
| Held-out pair accuracy | 80.5% | 28.9% | −32.0 percentage points [−42.4, −21.3] |
| Cumulative online contextual regret | 0.761 | 0.338 | −0.563 [−0.746, −0.399] |
| Held-out contextual policy regret | 0.0916 | 0.00694 | −0.109 [−0.136, −0.087] |

In preference BO, all three methods failed their initial GP fit on seed
115, leaving 24 completed seeds per method. The two EUBO variants matched
each other, including their failure. Compared with random pairs, the final
recommendation regret difference was inconclusive. Random pairs yielded
higher held-out ranking accuracy on this utility and test distribution.

All 75 contextual trials completed. The two context-aware implementations
returned identical decisions and recommendations under the matched settings.
They reduced both metrics relative to the blind LogEI control on this
objective, where the context directly determines the optimal decision.

The archived preference campaign used the SciPy default L-BFGS-B line-search
limit. Current reruns explicitly set `maxls=100` for both implementations.
Use the campaign's recorded commit when reproducing the archived failure counts.
See the [follow-up verification](../findings_and_validation/README.md#改善後の再検証) for the rerun evidence.
Separate replays of seeds 100, 110, and 115 reproduced all 18 records
apart from elapsed timings, including the three initial fitting failures.

### Reproduce the preference and contextual comparisons

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=src
python -m benchmarks.cross_library.advanced_bo.preference_context_comparison --output results/preference-contextual
python -m benchmarks.cross_library.advanced_bo.preference_context_comparison_report \
  results/preference-contextual results/preference-contextual-report
```

The campaigns use noise-free synthetic objectives and short budgets.
Independent preference implementations, noisy judgments, and mixed contexts
are outside the measured scope.

## Causal BO with a known intervention graph

The [causal benchmark](../../../../src/robotorchan/benchmarks/causal.py) supplies
the deterministic graph `X → M → Y ← Z` and the known maximum `Y = 0`.
Each method starts with the same six actual hard interventions, two for
each of the sets `{X}`, `{Z}`, and `{X, Z}`. All four methods make four more
interventions. The ordinary GP baseline proposes and trains only on joint
interventions, while the causal and random policies can choose the set.
GP-SCM uses the measured mediator from the shared initial and subsequent
records. It receives no additional observational dataset. Costs of the
three intervention sets are respectively 1, 1.5, and 3. Reported cost
includes initialization, and near-optimal means regret at most 0.01.

## Decoupled BO with asymmetric output costs

The [decoupled benchmark](../../../../src/robotorchan/benchmarks/decoupled/core.py)
uses Branin–Currin with output costs 1 and 3. Four common fully observed
Sobol points consume 16 of the common budget of 24. A coupled policy buys
both outputs at each proposed point. A decoupled policy can also buy one
eligible output. For Sobol proposals, the decoupled baseline samples an
affordable evaluation mask uniformly. EPIG uses the existing masked
acquisition over a finite Sobol candidate pool.

At each observed cost, the fitted GPs recommend posterior-mean
nondominated points in the same 64-point grid per seed. Hypervolume is
computed from the true responses of those recommendations using the
fixture's reference point. This scoring probe is held out from acquisition
and fitting. The cost curves carry the latest recommendation forward until
the next affordable measurement. Recommendation hypervolume can decrease
after a model update.

## Input-robust BO under deployment perturbations

The synthetic objective has a narrow peak and a lower, wider peak. Each
policy observes six shared initial points and five additional points at
their nominal inputs. A recommendation maximizes the fitted score over a
257-point grid. The nominal policy uses the GP posterior at the stated
input. The expected-reward policy uses BoTorch `InputPerturbation` and
`Expectation` to average over seven equally weighted offsets between −0.12
and 0.12, clipped to the domain. Both use qSimpleRegret with q=1. Deployment
regret is the difference between the best true expected deployment score
on the grid and the score at the recommended point. The nominal score
at that point is also recorded. This fixture uses a known discrete
perturbation law and evaluates expected reward.

## Lookahead BO on Branin

All three policies use the same six initial Sobol observations, the same
`SingleTaskGP` fit recipe, and four sequential queries. LogEI targets
improvement over the best observation. qKG values the posterior mean after
one fantasy observation, using four fantasies. The one-shot multi-step
tree uses two fantasies per stage and terminal posterior mean. On the
last query that policy switches to qKG so it plans within the remaining
budget. The outcomes report best observed Branin regret and acquisition
proposal time separately. The small restart, raw-sample, and fantasy
budgets bound CPU cost and affect the optimizer solutions.

## Causal, decoupled, robust, and lookahead results

- [Environment, budget, and source revision](causal_decoupled_robust_lookahead/manifest.json)
- [Seed-level checkpoints, numerical warnings, and outcomes](causal_decoupled_robust_lookahead/results.jsonl)
- [Final distributions and success counts](causal_decoupled_robust_lookahead/summary.csv)
- [Paired differences and 95% bootstrap intervals](causal_decoupled_robust_lookahead/paired.csv)
- [Checkpoint distributions](causal_decoupled_robust_lookahead/curves.csv)

![Median and interquartile bands for the final four Phase 6 comparisons](causal_decoupled_robust_lookahead/curves.png)

All 325 planned runs in the four final comparisons completed across 25
seeds. Separate pilots for seeds 100 and 115 reproduced all 26 outcome
records outside wall time. Across all Phase 6 campaigns, 1,647 of 1,650
runs completed. The three failures were the preference fits described above.

| Final comparison | Paired mean difference [95% interval] |
| --- | ---: |
| Causal GP-SCM minus joint-only GP: simple regret | −0.00455 [−0.01041, +0.00192] |
| Causal GP-SCM minus joint-only GP: cumulative evaluation cost | −2.10 [−2.80, −1.40] |
| Decoupled EPIG minus coupled EPIG: recommendation hypervolume | −39.2 [−144.6, +61.5] |
| Expected qSimpleRegret minus nominal qSimpleRegret: deployment regret | −0.0902 [−0.1512, −0.0296] |
| Two-step lookahead minus LogEI: simple regret | +0.530 [−1.119, +2.255] |
| Two-step lookahead minus LogEI: total proposal time in seconds | +27.36 [+24.24, +30.61] |

- **Causal**. GP-SCM reached regret at most 0.01 in 21 of 25 runs, compared
  with 16 for joint-only GP. GP-SCM incurred a lower intervention cost
  at the shared count. The regret and near-optimal-rate intervals include
  zero. The set-wise CBO policy reduced cost and incurred higher regret
  than the joint-only GP baseline.
- **Decoupled**. All methods reached the cap of 24. The EPIG and Sobol
  mask comparisons yielded hypervolume intervals spanning zero on this
  fixture.
- **Robust**. Mean deployment regret fell from 0.1069 to 0.0167, while
  the expected-reward policy sacrificed nominal score. Both had median
  deployment regret below 0.0005, so the mean deployment difference
  reflects the larger misses in some seeds.
- **Lookahead**. Median cumulative proposal times for LogEI, qKG, and the
  two-step policy were 0.34 s, 3.33 s, and 25.51 s. The two-step policy
  attained a lower median regret, while the paired mean difference had
  an interval spanning zero. Optimizer warnings were captured in 24
  two-step trials and six causal GP-SCM trials.

The analyzer checks trial coverage, matching initial records or initial
scores, cumulative costs, and final evaluation budgets. Pairwise intervals
use 10,000 percentile bootstrap resamples over common successful seeds.
Intervals are descriptive and pointwise, with no multiplicity adjustment.
The first launch slowed to a stall with seven concurrent workers. The
published ledger retains its 16 complete seed cohorts and uses a four-worker
replay for the nine remaining seeds. All methods within each seed use the
same worker count and one numeric thread per worker. The pooled wall times
describe this host and can reflect different contention between the two
batches. Numerical optimizer warnings are recorded separately from trials
that terminate with errors.

### Reproduce the final four comparisons

Use the [pinned CPU environment](../../README.md#reproduce-the-smoke-run).
The manifest records the execution commit, the dependency lock digest, and
the complete seed set. The host reports an Intel Xeon Platinum 8573C,
nine logical CPUs and approximately 10 GB of system RAM. The command
below uses four workers for a single replay of all 25 seeds.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=src
python -m benchmarks.cross_library.advanced_bo.advanced_bo_comparison --workers 4 --output results/causal-decoupled-robust-lookahead
python -m benchmarks.cross_library.advanced_bo.advanced_bo_comparison_report \
  results/causal-decoupled-robust-lookahead results/causal-decoupled-robust-lookahead-report
```
