# Acquisition optimizer benchmarks

The initial fixed-acquisition campaign shares its raw records with the [surrogate comparison](../surrogates/README.md#shared-fixed-acquisition-optimizer-protocol). The independent domain campaign is documented below.

## Mixed and constrained acquisition optimization

Each of the 25 seeds defines one fitted model per domain. The five-dimensional
continuous model uses the sparse quadratic fixture from the earlier optimizer
campaign. The three-dimensional mixed model fits the negated existing
`mixed_quadratic` objective. It uses a MixedSingleTaskGP with the categorical
kernel on coordinate 2. Each model has 32 training points. The mixed box and
mixed linear cases share their model and training data.

| Case | Search space | Candidate constraint |
| --- | --- | --- |
| Continuous + linear | Five real coordinates in [0, 1] | x0 + x1 ≤ 1 at each proposed point |
| Mixed box | x0 in [0, 1], integer x1 in {0,…,4}, nominal x2 in {0,1,2} | Domain bounds and valid levels |
| Mixed + linear | Same mixed domain | x0 ≤ 0.55 at each proposed point |

PosteriorMean is used at q=1 and qSimpleRegret with 64 seeded QMC draws at q=4.
Direct BoTorch and robotorchan's BoTorch dispatch use the same configuration.
Both enumerate 15 discrete assignments in the mixed domain and use pending
points for greedy selection at q=4. The population and sampling methods search
a joint batch. The acquisition counter forwards pending points to the
wrapped acquisition. Final scoring uses the entire returned batch with pending
points cleared. This compares within a case and q, on a shared score scale.

BoTorch uses three restarts, 32 raw samples and a 35-iteration cap. Random and
Sobol start with 256 proposed batches and evaluate only feasible batches.
SciPy Differential Evolution uses 12 generations, population multiplier 5
and no polish, with its actual acquisition count measured. Genetic Algorithm
uses population 32 and eight generations. The continuous case also uses
Particle Swarm, with 32 particles and eight iterations. The current PSO path
supports continuous and integer dimensions. The mixed categorical variants
use the other listed methods. CMA-ES requires the separate optional `cmaes`
package, which is absent from this campaign lock. Multiobjective NSGA-II and
nonlinear or inter-point constraints are outside these scalar acquisition cases.

Measured calls count t-batches forwarded through the acquisition, including
gradient evaluations. The data also record the number of input points in
those batches before pending augmentation. Warm-up, final verification and
constraint-only computations are excluded from the acquisition counts.
Optimizer timings include feasibility and initialization work during search
and reflect shared-host wall time. The methods use different search budgets.
Read attained value alongside the actual acquisition count and elapsed time.
The final feasibility check uses the box, exact integer/category membership
and total linear violation tolerance of 1e-7. Failed or infeasible trials are
included in feasibility counts and are excluded from quality statistics.

- [Optimizer manifest](manifest.json)
- [Raw candidates and trial outcomes](results.jsonl)
- [Feasibility and errors](feasibility.csv)
- [Acquisition quality, evaluations and timing](summary.csv)
- [Seed-paired differences from direct BoTorch](paired.csv)

![Acquisition quality versus measured evaluation count](quality-vs-evaluations.png)

### Observed optimization results

Of the 950 scheduled searches, 950 produced a feasible scored batch,
0 returned an infeasible batch and 0 raised an error.
Direct BoTorch and the robotorchan BoTorch dispatch matched on 150/150
seed, domain and batch-size pairs for outcome, coordinates, score and evaluation counts.

| Domain | q | Feasible scored | Infeasible | Errors |
| --- | ---: | ---: | ---: | ---: |
| continuous_linear | 1 | 175 | 0 | 0 |
| continuous_linear | 4 | 175 | 0 | 0 |
| mixed_box | 1 | 150 | 0 | 0 |
| mixed_box | 4 | 150 | 0 | 0 |
| mixed_linear | 1 | 150 | 0 | 0 |
| mixed_linear | 4 | 150 | 0 | 0 |

For mixed linear search at q=4, the median measured acquisition counts
were 2,395 for BoTorch and 279 for Differential Evolution. Their median final
acquisition values were −0.06089 and −0.06160 respectively. These are marginal
medians over the same 25 seeds. The paired table reports seedwise differences.

### Reproduce the domain campaign

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.cross_library.acquisition_optimizers.optimizer_domain_comparison \
  --seeds $(seq 100 124) --workers 7 --output-dir results/acquisition-domains
python -m benchmarks.cross_library.acquisition_optimizers.optimizer_comparison_report \
  results/acquisition-domains results/acquisition-domains-report
python -m benchmarks.cross_library.acquisition_optimizers.optimizer_comparison_plot \
  results/acquisition-domains-report/summary.csv results/acquisition-domains-report/quality-vs-evaluations.png
```

