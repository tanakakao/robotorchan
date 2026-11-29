# Phase 6 advanced BO comparisons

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

Use the pinned CPU environment in the [cross-library guide](../README.md).

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/cross_library/phase6_turbo.py --output results/phase6-turbo
python benchmarks/cross_library/phase6_turbo_report.py \
  results/phase6-turbo results/phase6-turbo-report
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
python benchmarks/cross_library/phase6_multifidelity.py --output results/phase6-mf --workers 7
python benchmarks/cross_library/phase6_multifidelity_report.py \
  results/phase6-mf results/phase6-mf-report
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
python benchmarks/cross_library/phase6_safe.py --output results/phase6-safe --workers 2
python benchmarks/cross_library/phase6_safe_report.py \
  results/phase6-safe results/phase6-safe-report
```

Preference, transfer, combinatorial, causal, contextual, decoupled, robust
and additional lookahead comparisons are open. The current experiments
use continuous designs and synthetic objectives.
