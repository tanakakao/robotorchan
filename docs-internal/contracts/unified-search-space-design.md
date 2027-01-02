# Unified Search Space & Mixed Variable Integration

## Scope and baseline implementation (before Phase 1)

This design addresses redundant mixed-domain declarations in Study and the default GP selection. It does not replace BoTorch, GPyTorch, existing optimizers, or specialized models.

- `src/robotorchan/study/search_space.py`: immutable named bounds, numeric parameter validation, strict lower < upper, insertion order determines tensor coordinates.
- `src/robotorchan/optim/domains/variable_space.py`: raw tensor bounds, integer dimensions, categorical values, fixed feature validation. Independent of model and backend. `is_mixed` means multiple variable kinds, not presence of discrete dimensions.
- `src/robotorchan/study/study.py`: create_study defaults to SingleTaskGP, qLogExpectedImprovement and botorch. Recommendation is an explicit component selection; existing restoration and contextual/decoupled contracts must remain intact.
- `src/robotorchan/study/generation.py`: resolves registered names/callables, checks bounds, samples initial candidates, trains and fits models, dispatches acquisitions and optimizer with raw coordinates, checks feasibility. Initial trials currently round integer draws; endpoint probabilities need review.
- `src/robotorchan/models/standard/single_task.py`: existing MixedSingleTaskGP accepts cat_dims and exposes fit. Reuse this wrapper, not a new GP.
- `src/robotorchan/optim/factory.py` and `dispatch.py`: BoTorch mixed route requires optimizer_options.fixed_features_list with every discrete coordinate fixed; ordinary continuous route is independent. Context-fixed values are merged in dispatch; conflicts currently raise.
- `tests/study/test_batch_mixed.py`: covers initial mixed candidates and mismatch validation; add actual post-initial model-based regression rather than relying on initial sampling alone.

## Target public API (implemented in Phases 2–4)

```python
from robotorchan.study import Continuous, Integer, Categorical, create_study

study = create_study(
    search_space={"x": Continuous(0.0, 1.0), "cat": Categorical([0, 1, 2])},
    direction="maximize",
    n_initial_trials=4,
    optimizer_kwargs={"raw_samples": 256},
)
study.optimize(objective, max_evaluations=5)
```

Legacy tuples remain continuous bounds. Numeric categorical codes are preserved (including nonconsecutive codes), not silently relabeled. A typed definition is the source of truth; derive raw bounds, names, dimensions, and allowed values from it. Extend existing SearchSpace rather than creating a competing Study class. Place reusable domain contracts in the domain layer if needed to avoid imports from optimization into Study; re-export from Study. Retain SearchSpace.bounds as an ordered numeric mapping. Keep Trial.params numeric for the initial implementation; string labels require explicit encoding/decoding, persistence and context contracts and are deferred until those can be tested.

Reject invalid names, bools, NaN/inf, duplicates, empty category sets, nonintegral integer endpoints, and reversed bounds. Existing bounds contracts require strictly increasing bounds, so single-valued typed variables are explicitly unsupported initially unless a fixed-variable contract is implemented and tested. No synthetic epsilon bounds. Preserve legacy numeric validation. For typed and explicit variable_space declarations, validate consistency of bounds and discrete semantics; legacy tuples plus explicit MixedVariableSpace remain supported. Avoid mutating caller mappings or tensors. Keep deterministic insertion order and category order.

## Default model policy

When no model or explicit recommendation is provided:
- No categorical dimension: existing SingleTaskGP (including integer-only).
- At least one categorical dimension: existing MixedSingleTaskGP, with cat_dims derived from raw coordinate positions (including all-categorical spaces, subject to runtime verification).

Explicit models (including SingleTaskGP on numeric codes) and recommendations win. For the known standard mixed model, supply cat_dims if absent and validate explicit equivalent indices; reject contradictory declarations. Do not introspect arbitrary callables to inject unsupported kwargs or silently change specialized models. Expand registered model-specific adapters only with explicit contracts and tests. Keep input transformations compatible with categorical semantics and raw coordinate bounds. Preserve default acquisition and optimizer. This intentionally changes default model behavior for existing categorical Study calls; document the migration and explicit SingleTaskGP escape hatch.

## BoTorch backend

Use existing mixed dispatcher and public BoTorch API. Detect discrete dimensions by integer_dims or categorical_dims, not is_mixed. If a mixed BoTorch call lacks fixed_features_list, enumerate the Cartesian product of legal integer and categorical values, covering every discrete dimension. Use ceil/floor for legacy integer bounds. Apply context-fixed discrete values before calculating cardinality; merge continuous context through existing validation. For manually supplied lists preserve subset/order semantics and existing conflict validation; do not overwrite. No generation for continuous-only calls or other optimizer backends.

Guard cardinality before materializing any product. Default maximum automatic configurations: 1024 (configurable positive integer; not a performance guarantee). Exceeding cap raises an actionable error with cardinality, manual subset or alternative backend guidance. No implicit truncation or optimizer switch. Avoid mutating nested optimizer_options. Explicit lists retain existing semantics. Verify purely discrete, q>1, constrained, contextual and all-fixed behavior against supported backend contracts; clearly reject unsupported combinations rather than claiming universal support.

## Integration

Use one domain normalization path at Study construction; use normalized metadata in create_study, direct Study construction, and CandidateGenerator as appropriate. Keep low-level optimizer inputs explicit and backward compatible; shared enumeration helper in domain layer, invoked by BoTorch dispatch or shared adapter, not duplicated per workflow. Factory and Workflow should consume the same normalized contract where they accept search-space metadata; preserve existing tensor-only APIs, compatibility decisions, and recommendations. Never inject categorical arguments into unrelated models. Keep constraints in raw coordinates, preserve initial trial validation, historical trial restoration, contextual and decoupled paths, and q-batch semantics. Reuse public APIs; no private API dependency or monkey patch.

## Implementation phases and acceptance

1. Audit/design (this document): establish ownership, defaults, compatibility and tests.
2. Typed SearchSpace: numeric Continuous/Integer/Categorical definitions, normalized domain, legacy tuples and explicit variable_space consistency, exports, validation and immutability tests.
3. Default models: shared selection, explicit override and known mixed-model cat_dims validation, actual fitting/posterior tests including integer-only and all-categorical.
4. BoTorch enumeration: bounded deterministic product, context, manual override, pure discrete and mixed tests; preserve other backends and continuous behavior.
5. Study/Factory/Workflow integration: actual objective loops with initial trials followed by at least two model-based proposals, manual legacy examples, explicit ordinary GP on mixed inputs, context/constraints/q-batch, historical restoration, recommendation, decoupled nonregression.
6. Documentation and Notebook migration: simple and advanced examples, exact original failure regression (4 initial + 1 model-based), additional repeated model-based iterations, numerical feasibility checks, CI and documentation links. Update existing examples without removing useful lower-level demonstrations.

Acceptance is runtime validation, not only constructor tests: all candidates satisfy declared domains, finite model/acquisition values where applicable, expected trial states and best result, no user configuration mutation, no regression of explicit choices. Stochastic optimization quality is evaluated separately; do not assert exact optimum from a handful of trials.

The baseline audit above describes the pre-development state. Phases 2–5 are implemented and passed CI at commit fb17ed7ba8b1462271b2a66aa535a763c564eeb6. Phase 6 updates Notebook 46 and existing user documentation and adds all-discrete and decoupled proposal validation tests. Phase 6 acceptance remains subject to CI. The standard mixed BoTorch q-batch path uses sequential candidate selection, not general joint discrete or mixed one-shot optimization. Decoupled custom proposers retain ownership of their model, acquisition and optimizer configuration; Study validates returned candidates. Numeric category codes and explicit specialized model arguments remain the supported boundary.
