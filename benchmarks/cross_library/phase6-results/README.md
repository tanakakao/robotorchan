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

These results describe two noise-free continuous problems at a short budget.
Longer runs, alternative high-dimensional methods, upstream TuRBO
reproduction and the other advanced BO families remain to be evaluated.
