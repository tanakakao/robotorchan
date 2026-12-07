# Acquisition integration

The acquisition layer follows a BoTorch-first policy: native BoTorch acquisitions are used
directly, while robotorchan owns only functionality that adds a distinct contract or algorithm.

| Area | Preferred path |
| --- | --- |
| Standard BO | Native LogEI, LogPI, UCB (`qUpperConfidenceBound` for MC qUCB), qLogEI, qLogNEI, `qProbabilityOfImprovement`, `qSimpleRegret` |
| Posterior sampling | `select_thompson_candidates` |
| Regression AL | `PosteriorVariance`, `PosteriorStd`; native qNIPV for batch AL |
| Level-set learning | `Straddle`, `BoundaryVariance`, `RandomizedStraddle` |
| Information-theoretic BO | Native MES / GIBBON |
| Lookahead | Native qKG / qMultiStepLookahead |
| Multi-objective | Native qLogEHVI / qLogNEHVI / qLogNParEGO; HVKG is not yet integration-tested |
| Multi-fidelity | Native MF-KG and cost-aware utilities |
| Predictive AL | `ExpectedPredictiveInformationGain` |

## Acquisition registry name index

The following names are documented here as implementation identifiers, not as new
algorithms or an exhaustive BoTorch catalog:

| Family | Registry identifiers |
| --- | --- |
| Batch / noisy improvement | `qLogExpectedImprovement`, `qLogNoisyExpectedImprovement` |
| Lookahead | `qKnowledgeGradient`, `qMultiFidelityKnowledgeGradient` |
| Multi-objective | `qLogExpectedHypervolumeImprovement`, `qLogNoisyExpectedHypervolumeImprovement`, `qLogNParEGO` |
| Regression active learning | `PosteriorVariance`, `PosteriorStd` |

See the compatibility contract below for the distinction between registry metadata
and executable runtime support. Theory chapters define acquisition utilities,
not a snapshot of these identifiers.

## Selection-time runtime guardrails

Theoretical coverage is not proof of executable support. Check the current acquisition,
posterior, and optimizer contracts together.

| Workflow | Current interpretation |
| --- | --- |
| `PosteriorVariance` / `PosteriorStd` | q=1; empirical ensemble posterior rejected |
| EPIG | q=1, single-output, joint Gaussian, finite target set |
| Straddle family | q=1; structured outputs need scalarization; ensemble unsupported |
| RandomizedStraddle | Current coefficient uses chi-square(2) beta and sqrt(beta) times std |
| qKG | Single-output registry contract; fantasize + one-shot required |
| Mixed qKG | q=1 dedicated mixed one-shot path runtime-validated |
| qMFKG | Single-output + multi-fidelity + fantasize + one-shot |
| Mixed qMFKG | q=1 dedicated mixed one-shot path runtime-validated |
| HVKG | Theory coverage only; not currently integration-tested |
| MF-MES | Theory coverage only; outside runtime-validated contract |
| Candidate constraints | Optimizer responsibility, not acquisition supports_constraints |

These entries are snapshots of documented integration boundaries. Check executable
tests before treating any combination as supported.

## Explicit limitations

Robotorchan-specific q=1 regression acquisitions do not claim structured-output or arbitrary
batch support. EPIG currently accepts an unbatched finite target set and rejects ensemble
posteriors explicitly. `PosteriorVariance`, `PosteriorStd`, `Straddle`, `BoundaryVariance`, and
`RandomizedStraddle` also reject ensemble posteriors until reduction semantics are defined.
Thompson sampling requires an explicit objective for multi-output models.
`BoundaryVariance` is a robotorchan-specific heuristic rather than a named literature method.

Mixed qKG and qMFKG support covers model construction, fantasy-aware acquisition evaluation,
cross-category fantasy decision points, and correctness-first candidate generation for `q=1`.
`optimize_mixed_one_shot_acqf` uses exact row-wise categorical enumeration so fantasy rows may
choose categories independently from the actual candidate. Ordinary `optimize_acqf_mixed`
remains invalid for this one-shot case because it fixes categorical features across the complete
augmented batch. Larger `q` and assignment spaces beyond the configured enumeration limit are
explicitly unsupported. See [Mixed one-shot optimization](../../../docs/optimization/mixed-one-shot-optimization.md).

These restrictions are deliberate: unsupported posterior shapes should fail clearly rather than
silently reducing the wrong dimension.

## Compatibility contract

The acquisition registry is intentionally a compatibility surface, not a catalog of every
BoTorch acquisition. Registered BoTorch entries include native `qProbabilityOfImprovement` (qPI),
which supports outcome constraints, and `qSimpleRegret`, which supports
unconstrained single-objective posterior utility, alongside standard MC, lookahead,
multi-objective, constrained, and multi-fidelity workflows. Native acquisitions documented above
but absent from the registry remain BoTorch-owned and are not implicitly recommended by the
capability selector.

Static compatibility enforces posterior sampling, fantasy, multi-fidelity, ensemble,
structured-output, and output-arity requirements.
A `COMPATIBLE` result means only that no contradiction was found in registered static metadata.
It does not prove constructor compatibility, sampler selection, objective semantics, optimizer
compatibility, or an executable end-to-end workflow. Those remain integration/runtime concerns.
In particular, an acquisition that does not
support multi-output posteriors must reject a model whose public contract is multi-output-capable;
checking only `TaskType.MULTITASK` is insufficient because `ModelListGP` is multi-output without
being a multitask model.

The current metadata remains deliberately conservative for qKG and qMFKG: they are registered as
single-output acquisition workflows. Scalarized or custom-objective extensions should be added
only with executable integration tests and corresponding metadata changes.

`supports_constraints` in the acquisition registry means **output / black-box constrained BO** has
a supported BoTorch composition path. It does not describe restrictions on candidate coordinates
and does not mean robotorchan constructs constraint callables or objectives automatically.
Candidate/input-space equality and inequality constraints belong to acquisition optimization and
use `robotorchan.optim.CandidateConstraints` on compatible search strategies.
Likewise, `supports_ensemble` means a compatible sampler/composition can be supplied, not that
every acquisition uses an empirical-ensemble sampler by default. Empirical non-GP ensemble
posteriors require `IndexSampler`; Gaussian posteriors, including MAP-SAAS model ensembles that
still expose a Gaussian posterior, use `SobolQMCNormalSampler`. The non-GP acquisition validator
enforces this distinction for explicitly supplied samplers, while
preserving BoTorch's lazy `IndexSampler` initialization when the acquisition sampler is `None`.

## Final integration rule

New acquisition functionality should first check whether BoTorch already exposes the required
algorithm. Native functionality should be integration-tested and documented instead of wrapped.
A robotorchan implementation is justified when it supplies a genuinely missing algorithm or a
robotorchan-specific contract.

## Future extensions

The current integration surface covers the scoped single-objective BO,
regression active learning, level-set learning, information-theoretic BO, lookahead,
multi-objective BO, and multi-fidelity/cost-aware integration.

Useful future extensions are intentionally left as separate work rather than implied support:

- integration coverage for Hypervolume Knowledge Gradient in multi-objective BO;
- constrained/custom-objective multi-objective acquisition examples;
- explicit ensemble reduction semantics for robotorchan-specific regression acquisitions;
- optional multi-fidelity MES coverage where it provides value beyond MF-KG.

These are extension items, not compatibility gaps in the documented current contracts.

### Ensemble / non-GP contract

Posterior sampling type, not the word "ensemble" in a model name, controls sampler selection.
`make_model_sampler` maps Gaussian posteriors to `SobolQMCNormalSampler`, empirical ensemble
posteriors to `IndexSampler`, and DeepGP empirical trajectory posteriors to `StochasticSampler`.
Runtime coverage includes MAP-SAAS Gaussian ensembles, tree-based empirical ensembles, and
DeepGP stochastic posteriors. See [Posterior sampling](../../../docs/optimization/posterior-sampling.md).

Robotorchan-specific active-learning acquisitions continue to reject empirical ensemble
posteriors explicitly. Defining variance, boundary, or predictive-information scores across
ensemble members requires an intentional reduction semantics; silently treating empirical
spread as Gaussian posterior variance would change the acquisition meaning. Ensemble AL remains
a future extension until that semantics is specified and tested.

## Theory-to-implementation correspondence

The theory hierarchy intentionally covers a broader decision space than robotorchan's local
acquisition package. Use the following ownership categories when reading the documentation.

| Theory / decision area | Runtime owner | robotorchan correspondence |
| --- | --- | --- |
| Improvement / confidence-bound BO | BoTorch native | integration-tested; no local wrapper |
| Batch / noisy BO | BoTorch native | integration-tested; no local wrapper |
| Information-theoretic BO | BoTorch native | MES / GIBBON integration path |
| Lookahead | BoTorch native | qKG / qMultiStepLookahead integration path |
| Multi-objective BO | BoTorch native | qLogEHVI / qLogNEHVI / qLogNParEGO integration path |
| Constraints | BoTorch composition | theory coverage; no local acquisition class implied |
| Regression AL | robotorchan + BoTorch | local variance/std; native qNIPV |
| Predictive AL | robotorchan | `ExpectedPredictiveInformationGain` |
| Level-set learning | robotorchan | `Straddle`, `RandomizedStraddle`, `BoundaryVariance` |
| Multi-fidelity / cost-aware BO | BoTorch native | MF-KG and cost-aware integration path |
| Posterior sampling | robotorchan utility over BoTorch | `select_thompson_candidates` |
| Non-GP compatibility | robotorchan helper | acquisition validation helpers |

The local public API is therefore intentionally smaller than the theory catalog. A theory chapter
is not a request to duplicate a BoTorch acquisition under a robotorchan alias.

### Public API contract

The locally owned acquisition surface is:

```text
BoundaryVariance
ExpectedPredictiveInformationGain
PosteriorStd
PosteriorVariance
RandomizedStraddle
Straddle
make_non_gp_acquisition
select_thompson_candidates
validate_non_gp_acquisition
```

`tests/acquisition/test_public_api.py` locks this list explicitly. Additions require a distinct
robotorchan algorithm or contract; documentation coverage alone is not sufficient justification.

### Correspondence status

The theory chapters, practical optimization guides, status table, package exports, and public-API
test are consistent with the current ownership policy. Remaining items listed under
**Future extensions** are intentionally unsupported or not yet integration-tested rather than
silently implied by the theory documentation.

## Constraint semantics: output vs candidate space

Robotorchan keeps two different notions of constraints separate:

| Constraint kind | Example | Runtime layer | Contract |
| --- | --- | --- | --- |
| Output / black-box | predicted `g(x) <= 0` | acquisition/objective | `supports_constraints` |
| Candidate / input-space | known design rule | acquisition optimizer | `CandidateConstraints` |

The acquisition registry must therefore never be used to infer candidate-space feasibility
support. Conversely, a search strategy accepting `CandidateConstraints` says nothing about
whether the selected acquisition models uncertain black-box feasibility. `CandidateConstraints`
covers linear inequality/equality constraints and BoTorch-native nonlinear inequalities.
Nonlinear feasibility uses `callable(X) >= 0`; this optimizer convention is intentionally
independent from output-constraint sign conventions.

## Cross-family mixed-input heterogeneous integration (Phase 9)

The integration test `tests/integration/test_phase9_mixed_heterogeneous.py`
combines a native categorical-kernel `MixedSingleTaskGP` (two regression
outputs) with a `MixedBinarySingleTaskGPClassifier` (binary feasibility).
`HeterogeneousModel` owns output selection without manufacturing a shared
regression/classification posterior. The semantic layer binds the regression
objective, same-model continuous constraint, and classification probability
of feasibility. The acquisition preserves a BoTorch MC objective and weights
it by explicit marginal classifier feasibility for q=1 or q=2.

For discrete candidate variables, q=1 uses BoTorch's
`optimize_acqf_mixed` with enumerated categorical assignments. The q=2
smoke path holds the categorical feature fixed in the sampling optimizer.
This does not claim arbitrary discrete joint-q categorical assignment
coverage or correlation between classifier feasibility events. Additional
MultiTask/high-dimensional combinations retain their separate tests and
capability boundaries.

## Native acquisition capability selection

The registry includes analytic q=1 acquisitions `ExpectedImprovement`, `LogExpectedImprovement`, `ProbabilityOfImprovement`, `UpperConfidenceBound`, `PosteriorMean`, `NoisyExpectedImprovement`, `LogNoisyExpectedImprovement` and Monte Carlo acquisitions `qExpectedImprovement`, `qNoisyExpectedImprovement`, `qExpectedHypervolumeImprovement`, and `qNoisyExpectedHypervolumeImprovement`. Static metadata does not establish runtime compatibility.

## Specialized native acquisition selection

- `qMultiStepLookahead`: posterior_samples, no declared maximum q, fantasy support, one-shot optimization.
- `qMaxValueEntropy`: joint_gaussian, maximum q=1, fantasy support.
- `qMultiFidelityMaxValueEntropy`: joint_gaussian, maximum q=1, multi-fidelity model, fantasy support.
- `qJointEntropySearch`: joint_gaussian, no declared maximum q.
- `qPredictiveEntropySearch`: joint_gaussian, no declared maximum q.
- `qLowerBoundMultiObjectiveJointEntropySearch`: joint_gaussian, no declared maximum q.
- `qMultiObjectivePredictiveEntropySearch`: joint_gaussian, no declared maximum q.
- `qLowerBoundMultiObjectiveMaxValueEntropySearch`: joint_gaussian, no declared maximum q.
- `AnalyticExpectedUtilityOfBestOption`: joint_gaussian, maximum q=2, preference model.
- `qExpectedUtilityOfBestOption`: posterior_samples, no declared maximum q, preference model.
- `PairwiseBayesianActiveLearningByDisagreement`: joint_gaussian, maximum q=2, preference model.
- `ExpectedHypervolumeImprovement`: marginal_moments, maximum q=1.

These are static requirements, not runtime validation. Method-specific constructor inputs, exact batch restrictions, and posterior compatibility must be checked separately.


## Native decoupled hypervolume knowledge gradient

| Acquisition | Model requirements | Optimization requirements |
| --- | --- | --- |
| `qHypervolumeKnowledgeGradient` | Independent output-wise ModelList with masked fantasy support; reference point | One-shot augmented candidates |
| `qMultiFidelityHypervolumeKnowledgeGradient` | Same masked fantasy support, multi-fidelity models, target fidelities and projection | One-shot augmented candidates with fidelity structure |

Both constructors are resolved directly from BoTorch by the acquisition factory.
The boolean evaluation mask describes actual evaluation rows, not auxiliary
fantasy Pareto rows. Partial observations are represented by separate training
datasets per output. Forward and gradient tests cover the native acquisitions;
joint candidate/mask optimization and cost-aware incremental value are separate
integration gates. Standard mixed optimization is not a valid one-shot backend.
Ensemble, outcome-constrained, and classification combinations are not claimed
as supported. Workflow selection remains conditional on model and optimizer
requirements.


### Finite-decision-set single-objective KG

`qDecoupledKnowledgeGradient` uses native ModelListGP masked fantasies and
maximizes posterior expected linear utility over a fixed terminal decision set.
It subtracts the current terminal value and averages over fantasies. Independent
zero-weight outputs have no information value for this utility. This is a
finite-set approximation, not continuous one-shot KG. Pending evaluations and correlated outputs are not supported.


The finite-set KG also accepts independent Gaussian upper-bound outcome
constraints via `constraint_indices`, `constraint_thresholds` and
`infeasible_utility`. Terminal expected utility is the feasible objective
mean weighted by joint feasibility probability plus the infeasible payoff
weighted by failure probability. Abstention at the same payoff is allowed.
Constraint outputs must have zero objective weights. This is a decision
utility, not a hard posterior feasibility guarantee. The generic workflow
registry remains conservative until constrained optimizer integration is tested.


### Decoupled predictive information gain

`qDecoupledExpectedPredictiveInformationGain` reuses joint Gaussian EPIG for
each independently modeled output, selecting only candidate rows assigned to
that output. The weighted sum is the expected mutual information for a target
output and target location drawn from the specified prediction distribution.
Weights are normalized across all outputs, not only observed outputs. Positive
per-output observation noise variances are required. This is predictive
information gain, not information about the optimizer or Pareto front.

### Heterogeneous masked active learning

`qDecoupledActiveLearning` composes child acquisitions on selected candidate
rows of a `HeterogeneousModel`. Explicit utility weights are required; child
posterior and batch requirements remain applicable. The registry marks this
as requiring a heterogeneous model, not a standalone SingleTaskGP acquisition.

### Particle-based heterogeneous knowledge gradient

`qDecoupledParticleKnowledgeGradient` estimates finite-decision-set value of
information using joint posterior particles and simulated Gaussian or categorical
observations. A user-supplied utility maps decision-set samples to scalar rewards,
including class probabilities, ordinal utilities and feasibility penalties.
Likelihood reweighting is approximate and can suffer particle degeneracy or
finite-sample negative estimates. Use derivative-free candidate optimization.


## Temporal information acquisitions

The following local classes are available through the public acquisition facade
and named factory. They retain the original temporal constructor contracts.

| Acquisition | Required posterior / contract |
|---|---|
| TemporalIntegratedVarianceReduction | Scalar joint Gaussian; future reference rows and observation variance |
| TemporalInformationGain | Scalar joint Gaussian; joint reference information and reference jitter |
| TemporalUncertainty | Scalar joint Gaussian; noisy candidate-batch information |
| TemporalLevelSetReduction | Scalar joint Gaussian; current boundary weights and threshold |
| TemporalConditionalVarianceReduction | Scalar joint Gaussian; conditional on pending locations |
| TemporalConditionalInformationGain | Scalar joint Gaussian; incremental joint reference information |
| TemporalConditionalLevelSetReduction | Scalar joint Gaussian; pending conditioning with fixed boundary weights |
| TemporalClassificationInformationGain | Joint class-probability samples; at most 256 joint candidate and pending label states |

These acquisitions support joint batch scoring, not arbitrary output or preference
models. Temporal classification information uses marginal reference labels, not
joint reference-label information. Availability filtering and time-fixed candidate
optimization remain separate responsibilities. Registry membership is not evidence
that a generic Study manages temporal clocks or pending labels automatically.

See [Temporal Active Learning theory](../../../docs/theory/temporal_active_learning.md)
and [Notebook 91](../../../examples/notebooks/91_temporal_factory.ipynb).


Deadline-aware masked acquisitions:

- TemporalDecoupledInformationGain: independent ModelListGP, conditional information.
- TemporalDecoupledKnowledgeGradient: independent ModelListGP, matched fantasy samplers.
- TemporalHeterogeneousInformationGain: independent heterogeneous child posteriors.
- TemporalDecoupledParticleKnowledgeGradient: heterogeneous conditional particles.

Use optimize_temporal_decoupled with a derivative-free backend, explicit evaluation
masks, arrival clocks and cost budget. The paid mask is not the timely mask.
The legacy model/acquisition-only recommendation does not enumerate these methods.
