# Quality improvement — Phase 1: API and architecture audit

Audit date: 2026-12-16 JST. Baseline main commit:
`8dbfa8a45cca50509d087f55cbe4fc998f71f7e7`.

## Scope and evidence

The complete Git tree (not truncated) was inventoried; all 14 top-level
package entry points were read. Selected dispatcher, Study, temporal optimizer,
factory, registry, capability and workflow implementations and existing audit
scripts were inspected. This is a targeted static audit, not an exhaustive
function-level review or runtime certification of all 563 source Python files.
The local environment could not resolve github.com for a git checkout; GitHub
API reads were available. No test suite, runtime audit script, import benchmark,
or numerical experiment was executed locally. No production code was changed.

At inspection, the baseline documentation-link workflow succeeded and its CI
was queued ([run](https://github.com/tanakakao/robotorchan/actions/runs/49769815167)).
The preceding main revision had successful CI. Do not infer that a queued run passed.

## Inventory

| Package | Python files | Literal top-level __all__ entries |
| --- | ---: | ---: |
| root | 1 | 1 |
| acquisition | 34 | 86 |
| benchmarks | 139 | 128 |
| causal | 13 | 13 |
| models | 170 | 160 |
| objectives | 2 | 7 |
| optim | 85 | 81 |
| physics | 39 | 104 |
| reduction | 5 | 14 |
| semantics | 11 | 21 |
| study | 7 | 9 |
| temporal | 48 | 85 |
| uncertainty | 2 | 4 |
| workflow | 7 | 21 |
| Total | 563 | 734 |

Counts include package initializers and re-exports, not distinct objects or
supported algorithm counts. No duplicate literal name within a top-level
`__all__` was found. Nested module exports and dynamically resolved runtime
objects are not included. A large public inventory is a maintenance risk,
not a defect or a reason to remove features.

Use existing tools rather than creating another inventory framework:
[model audit](../../scripts/audit_model_api.py),
[acquisition audit](../../scripts/audit_acquisition_api.py),
[acquisition/optimizer matrix](../../scripts/audit_acquisition_optimizer_matrix.py).
Existing tests include [component selection](../../tests/workflow/test_component_selection.py),
[optimizer dispatcher](../../tests/optim/contracts/test_optimizer_dispatch.py),
[optimizer factory](../../tests/optim/contracts/test_optimizer_factory.py),
[variable space](../../tests/optim/domains/test_variable_space.py), and
[typed Study space](../../tests/study/test_typed_search_space.py).
These paths were found in the baseline tree; the audit scripts and selected
component-selection test source were inspected. Test presence is not proof
of runtime coverage.

## Findings and prioritized backlog

P1 = first improvement wave, P2 = subsequent targeted validation.
C = statically confirmed API/design inconsistency or usability issue;
R = maintainability risk with observed evidence;
V = validation gap, not a demonstrated defect.

| ID | Priority/type | Finding | Next phase |
| --- | --- | --- | --- |
| Q01 | P1 C | Low-level Mixed optimizer requires bounds both in the call and space | 2 |
| Q02 | P1 C | Study accepts approximate equality but dispatch requires exact equality | 2 |
| Q03 | P1 C | Dispatcher/factory normalize scalar names; workflow inventory uses exact names | 2–3 |
| Q04 | P1 R | Capability resolution repeated in dispatch and workflow | 3 |
| Q05 | P1 R | Temporal mixed/output fidelity share candidate-pool and scoring mechanics | 4 |
| Q06 | P1 V | Cross-feature compatibility and runtime contracts | 4 |
| Q07 | P2 V | Numeric robustness on newly added functionality | 5 |
| Q08 | P2 V | Runtime performance and import/memory costs | 6 |
| Q09 | P2 R | Public API tiers and entry-point documentation | 7 |
| Q10 | P2 V | Wheel/optional dependency/platform release evidence | 8 |
| Q11 | P1 C | Redundant Factory forwarding and unclear preferred entry points | 2–3, 7 |

### Q01–Q02: variable space ownership and bounds consistency

[dispatch](../../src/robotorchan/optim/dispatch.py) lines 60–99 requires
both `bounds` and `variable_space` (when using a mixed space) and uses
`torch.equal`. [SearchSpace](../../src/robotorchan/study/search_space.py)
lines 103–145 derives float64 bounds, validates supplied space using
`torch.allclose(variable_space.bounds.to(bounds), bounds)`, and returns
the supplied space unchanged. [CandidateGenerator](../../src/robotorchan/study/generation.py)
lines 108–109 rebuilds bounds and lines 240–251 passes both to the optimizer.
Consequently an explicitly supplied space with a small nonzero coordinate
difference can pass the Study validation and fail dispatcher validation
when model-based candidate generation is reached. This is a source-derived
failure path, not an executed reproduction.

Exact checks also appear in
[temporal mixed fidelity](../../src/robotorchan/optim/temporal_mixed_fidelity.py)
line 127, [temporal output fidelity](../../src/robotorchan/optim/temporal_output_fidelity.py)
line 149, [temporal combinatorial](../../src/robotorchan/optim/temporal_combinatorial.py)
lines 107 and 300, [temporal AL](../../src/robotorchan/optim/temporal_active.py)
line 163, and [dynamic loop](../../src/robotorchan/optim/dynamic_loop.py)
line 174.

Acceptance: use a single authoritative domain definition where possible;
preserve existing valid calls, reject truly conflicting bounds explicitly,
and adopt one documented policy for dtype/device/precision. Test exact,
near-equal, conflicting and legacy inputs through both Study and dispatcher.
Do not silently change a legal domain or relax feasibility. Existing typed
Study defaults already select MixedSingleTaskGP and infer cat_dims; preserve
that behavior, rather than rebuilding Study.

### Q03–Q04: naming and capability consistency

[create_optimizer](../../src/robotorchan/optim/factory.py) lines 248–276
accepts case-insensitive scalar dispatcher names, while
[workflow components](../../src/robotorchan/workflow/components.py)
lines 555–687 uses exact dictionary keys for capability lookup.
For example uppercase BOTORCH is accepted by the scalar factory but is
not a recognized key in the component lookup; the latter returns UNKNOWN.
Confirm the end-to-end behavior in a regression test before changing it.
Dedicated names need not become case-insensitive without an explicit policy.

Dispatch lines 101–114 and workflow components lines 655–668 independently
select mixed-specific capability descriptors for botorch, ga and cmaes.
The descriptors themselves are shared, which is good; resolving the effective
descriptor in multiple places creates drift risk. Workflow recommendation
also has additional pair-level rules in
[recommendation.py](../../src/robotorchan/workflow/recommendation.py).
Pair constraints and runtime argument validation must remain distinct from
individual component capabilities.

Acceptance: use existing capabilities and registry contracts; establish a
shared scalar name/effective capability resolution path if regression tests
confirm the need. Validate list/create/check/recommend agreement for supported,
unsupported and conditional cases. Retain explicit unknown status when
metadata is genuinely absent; do not treat conditional support as universal.

### Q05: verified shared mechanics, not indiscriminate consolidation

The two temporal fidelity optimizers (mixed fidelity lines 125–180;
output fidelity lines 137–205) both sample candidate batches, validate fixed
features, assign context/time, screen budget feasibility, temporarily set the
acquisition evaluation mask, evaluate finite utility and compute cost-adjusted
scores, restoring the mask in a finally block. They already reuse sampling,
constraint evaluation and domain validation. Their mathematical differences
are real: candidate-level fidelity versus expanded output-specific fidelity,
different assignment enumeration, constraint semantics, and returned values.

Acceptance: compare behavior and edge cases with existing tests first;
extract only truly identical mechanics when this reduces complexity. Preserve
ordering, masks, costs, constraints, result shape and exception restoration.
Do not collapse distinct fidelity semantics or add a generic temporal framework.

### Dependency review (observed imports in selected files)

| Importing module | Cross-package imports observed |
| --- | --- |
| study/generation | acquisition, models, optim |
| study/search_space | optim |
| acquisition/registry | models |
| workflow/components, recommendation | acquisition, models, optim |
| workflow/problem | models, optim |
| workflow/selector | models |
| optim/dynamic_loop | acquisition, models, temporal |
| optim/temporal_mixed_fidelity, temporal_output_fidelity | temporal, workflow |
| optim/temporal_decoupled | workflow |
| optim/temporal_transfer | temporal |
| optim/temporal_safe | semantics |
| optim/temporal_active | acquisition |

These are explicit textual imports (including local imports) in the inspected
files, not a whole-package import graph. The bidirectional optim/workflow
package relationship merits review of initialization and ownership boundaries,
but does not establish a runtime circular import. Do not move modules or
introduce a new dependency layer solely on this evidence.

### Q06–Q10: bounded follow-up

- Q06: prioritize representative mixed + constraints + q-batch, temporal +
  decoupled/fidelity, physics + mixed/fidelity and physics + causal where
  mathematically meaningful. Record unsupported combinations explicitly;
  do not mandate support for the full Cartesian product.
- Q07: use targeted tests for new numerical failure modes, extreme inputs,
  posterior validity, reproducibility and relevant dtype/device combinations.
  Existing [scientific audit](scientific-validity-phase8-final.md) is a scoped
  conditional pass; do not reopen it wholesale.
- Q08: measure representative fit/predict/propose/import paths and peak
  memory; optimize only measured bottlenecks. CI optimization already has
  its own workstream; do not duplicate it.
- Q09: classify basic/specialist/experimental API with existing exports
  retained unless a compatibility/deprecation decision is made. Document
  one preferred entry point for each common task and explicit alternatives.
- Q10: inspect installed-wheel imports with minimal/optional dependencies,
  supported Python versions and Windows/Linux evidence; align compatibility
  promises with measured coverage. Do not trigger a release in this audit.

### Q11: redundant constructor forwarding and preferred entry points

User-reported usability issue: `create_acquisition("qGaussianParameterInformationGain",
P, sensitivity, covariance)` provides no construction semantics beyond calling
the original class. The same arguments are required. The public constructor
is already exported by the acquisition package. The
[acquisition factory](../../src/robotorchan/acquisition/factory.py) resolves
the name and forwards arguments unchanged; the
[model package](../../src/robotorchan/models/__init__.py) does the same for
`create_model`. Wrapping named `make_*` builders in these factories is
another level of indirection. This is a usability concern, not a numerical bug.

Prefer direct class constructors and direct public builders in hand-written
examples and notebooks. Retain string resolution for configuration-driven
execution, automated method selection, benchmarking, and Study where
appropriate. A builder performing real assembly, inference or transformation
is distinct from a pure name resolver: for example
[make_calibration_information_gain](../../src/robotorchan/acquisition/active_learning/parameter_design.py)
constructs sensitivity and conditional covariance functions, while
[make_colabo_acquisition](../../src/robotorchan/acquisition/colabo.py)
draws paths and finds approximate extrema. Do not remove such builders or
force them into new classes merely for naming uniformity.

Acceptance: inventory direct constructors, meaningful builders, pure
resolvers and actual dispatchers across model/acquisition/optimizer APIs;
document the preferred path for each. Update representative examples to
direct typed calls where the method is statically known; extend existing
tests to verify factory/direct semantic equivalence and configuration-based
usage. Keep existing public factories and named configuration contracts
compatible unless a separate deprecation decision is made. Avoid adding
new forwarding aliases, new mandatory abstractions or implicit algorithm
selection simply to justify a factory. Verify that dispatcher functionality
such as mixed backend routing is retained. Phase 2 establishes the API
policy, Phase 3 reviews registry integration, and Phase 7 aligns examples
and documentation. Scope changes according to actual evidence.

## Exit and handoff

The complete top-level export inventory, selected dependency edges, concrete
API inconsistencies, risk locations and bounded next-phase criteria are
recorded. Phase 1 scoped static inventory is complete, subject to PR review
and CI; exhaustive static dependency analysis, runtime reproduction and
performance remain outstanding. No confirmed critical numerical defect is
claimed. No files are removed or APIs modified. Phase 2 starts with Q01–Q03 and Q11 policy
and regression tests, using one coherent patch rather than a separate PR for
every function. Confirm current main and open changes before implementation.

## Phase 3 follow-up: builder roles and constructor discovery

The 11 registered model builders and 10 registered acquisition builders are
not all forwarding aliases. Initial classification from registry contracts
and representative source inspection:

| Registered builder(s) | Role and design question |
| --- | --- |
| make_dynamic_gp, make_temporal_weighted_gp, make_temporal_local_gp | History/noise policy plus GP assembly; expose reusable components and investigate overlapping history handling. |
| make_dynamic_model_list, make_temporal_decoupled_model, make_temporal_heterogeneous_model | Output-specific model assembly; preserve genuine output/history semantics. |
| make_temporal_binary_graph_gp, make_temporal_ski_gp, make_temporal_svgp, make_temporal_multioutput_svgp | Structured kernel or approximation recipes; assess overlap with existing native constructors and class names. |
| make_multioutput_streaming_gp | Fitted-member conversion; not a generic unfitted constructor. |
| make_calibration_information_gain, make_particle_calibration_information_gain, make_model_discrimination_information_gain | Mathematical transformation of external posterior or hypotheses; not mere name forwarding. |
| make_colabo_acquisition | Path sampling and extrema optimization; significant method construction. |
| make_pibo_acquisition | Iteration-dependent weighting of a supplied native acquisition; composition rather than an independent posterior. |
| make_dynamic_acquisition, make_temporal_classification_acquisition | Select and configure existing analytic/MC utility by method and q; assess whether generic selection is sufficient. |
| make_forecast_logei, make_temporal_logehvi, make_forecast_logehvi | Target-time reference/partition and scenario composition; retain mathematical contracts. |

Initial implementation: resolve the original constructor consistently in
factory, Study and recommendation introspection. Preserve concrete-class
list and lookup defaults; offer complete discovery including registered
builders and classify builders in the explicit auto/inventory workflows.
Prior-guided BO builders are not inherently temporal; classify their
verified scalar non-temporal contract conditionally. Do not claim general
support for arbitrary builder combinations or automatic initialization.

Naming is a separate decision: method importance is independent of whether
implementation uses a class, function, or composition. Compare existing
scientific method names, collisions (e.g. TemporalBinaryGraphGP already
exists), actual returned types, signatures, usage, and maintenance cost.
Do not bulk rename make_* or create classes solely to look like models.
Keep existing callable identity and compatibility. BoTorch-first is a
principle of reuse and interoperability, not mandatory API spelling.
This inventory is a starting classification, not an exhaustive function-level
audit of all public make_* utilities; follow-up reviews must inspect code.

### Dynamic and weighted GP composition follow-up

Dynamic history already returns selected indices and weights. The previous
Dynamic GP called the weighted GP builder after selection, causing a second
history window and weight computation. Reuse the selected rows and weights;
share only the fixed-noise power-likelihood transformation. Preserve the
minimum weight, arrival rules, stable ordering, untransformed likelihood,
and existing continuous and mixed return types. Expose native covariance
customization through covar_module or cont_kernel_factory; the default
continuous time_lengthscale does not parameterize the native mixed kernel.
Independent model-list children must not share supplied mutable kernel,
mean or outcome transform modules. Retain the existing builders because
history and covariance assembly are substantive, not mere forwarding.
Document independent tensor preprocessing plus native GP construction.

### Public method IDs and mixed Dynamic GP defaults

Each registered builder now has an explicit public_name distinct from its
implementation name. Complete method listings and auto selection use the
public name, while the original make_* identifier and callable remain
compatible. This is one metadata entry per method, not duplicate classes or
forwarding aliases. Distinguish TemporalBinaryGraphFromHistory from the
existing TemporalBinaryGraphGP class and TemporalSKI from the implementation
class TemporalSKIGP. Test identity, disjoint names and workflow parity.

Dynamic GP mixed inputs now use the native MixedSingleTaskGP sum/product
kernel with space-time Matern-5/2 times OU continuous components. Keep its
category-only main effect: the complete covariance is not fully separable
in time. Both continuous components initialize the time lengthscale; no user
kernel is necessary. This changes the previous mixed default intentionally.
Explicit continuous-kernel factories remain an escape hatch. Mixed
multi-fidelity has a separate covariance contract and is not changed here.
The Guide keeps explanatory text rather than executable code, per existing
ownership rules. Regression tests cover both time-only and spatial mixed
inputs and discounted observations.

### Calibration acquisition builder composition

Grouped model discrimination previously constructed complete particle EIG
objects for every calibration merely to access their prediction callback.
Share the conditional-moment callback construction instead, creating only
one final acquisition and one copy of the base samples. Preserve grouped
mixture weighting, joint observation covariance and parameter uncertainty.
The three calibration builders now forward optional X_pending to their
existing acquisition classes (joint-design information, not a different
conditional utility). Particle base samples must cover candidate and pending
rows. Regression tests compare canonical factory use with direct joint
candidate evaluation and explicit grouped mixture information. No new
acquisition class is introduced.

### Scalable and weighted model builder contracts

TemporalSVGP and TemporalMultioutputSVGP choose trainable inducing points
for continuous inputs and fixed observed inducing rows for mixed inputs
when learn_inducing_points is omitted. Explicit unsafe mixed learning still
raises; no rounding or silent category relaxation. TemporalLocalGP now
supports the existing mixed exact GP after the same local row selection.
Optional cont_kernel_factory is forwarded for mixed SVGP, local and weighted
GP recipes; defaults remain native, and continuous inputs reject this option.
These methods are temporal sampling or weighting recipes, not necessarily
OU covariance models: unlike DynamicGP, they do not imply a specific
covariance. Preserve caller-filtered observation availability and standard
underlying fit/posterior contracts. No new model class is required.

### Cross-cutting constructor contract verification

Study now uses the resolved mixed domain to supply categorical dimensions
for constructors explicitly declaring cat_dims, regardless of timed or
ordinary ask. Explicit categorical assignments must match the domain;
negative dimensions are normalized. This generalizes the existing mixed
exact GP check and removes the timed-only injection. Constructors without
an explicit cat_dims parameter are not rewritten or forced into a model
class. Tests cover ordinary Local GP Study, canonical/legacy names and
mismatched category assignments before any trials.

Verify every registered builder's public/legacy identity and component
contract across static BO, temporal mixed BO, classification AL, masked
AL and forecast BO. The check is about metadata/selection parity, not
proof that every pair of builders can be trained or composed. Dedicated
streaming conversion, calibrated external posteriors and masked workflows
retain their own input contracts. Keep native-class-only lookup and
legacy builder lists for compatibility. Remaining broader mathematical
interop and numerical robustness belong to the subsequent audit phases.

### Non-temporal mixed variational defaults

Extend the fixed-inducing default beyond temporal builders to native mixed
variational regression and binary/multiclass/ordinal classification,
including spectral mixture, Gibbs, NNGP, and binary multi-fidelity variants.
Student-t and contaminated scalar mixed surrogates reuse the regression
constructor and inherit the default. Existing continuous model defaults
and explicit learn_inducing_points=True calls remain unchanged; the latter
are not a guarantee of categorical validity. Freeze locations, not the
variational distribution or covariance parameters. Tests exercise actual
regression and multiclass training, robust response models, and public
classifier signatures. Structural task indices, input transforms and
learned embeddings require separate contracts; do not mechanically freeze
all models with a discrete variable. This is an initial non-temporal audit,
not a complete inspection of every surrogate and acquisition implementation.

### Structural-index model audit

Reuse one raw structural-ID validation in binary and multiclass/ordinal
multitask, contextual and hierarchical kernels, nonstationary binary
multitask and heavy-tail multitask regression. Fractional, nonfinite and
negative IDs must fail before constructing an IndexKernel; do not round or
truncate them. Preserve the max-ID-plus-one indexing and existing covariance
and rank contracts. Default inducing locations are fixed for these indexed
variational models, including inherited block-design classifiers. Expose
explicit learning on direct constructors where previously implicit; this
opt-in does not validate optimized IDs. Tests cover the actual fitted
classification locations, robust regression defaults and invalid IDs.
Exact mixed multitask and reduced mixed multitask already preserve structural
columns outside continuous covariance/reduction. Pairwise GP uses native
Laplace inference rather than variational inducing rows; no analogous change.

### High-dimensional and acquisition contract audit

One-hot SAAS, MAP-SAAS and orthogonal additive models previously derived
all allowed categories from observations, which prevented optimization over
valid but not yet observed levels. Add an optional categorical_values
vocabulary to the existing shared transform and its five model consumers.
Require exact categorical dimensions and finite, unique representable codes;
reject observations outside the vocabulary. Preserve observed-only behavior
when omitted. Study supplies the declared domain to constructors explicitly
accepting it. Prediction on declared but unobserved categories remains
prior/model dependent, not a guarantee of extrapolation accuracy.
Normalize feature indices without truncating floats or accepting bools.
Non-GP acquisition validation now checks ownership and does not bypass the
unsupported-sampling check on lazy sampler initialization. Reduced GP and
ALEBO have distinct coordinate contracts; causal proposal already delegates
candidate optimization and requires explicit cross-intervention scores.
No new class or acquisition wrapper is needed for these fixes.

The strict feature-index validator must preserve the existing tensor-like
fidelity input contract. Accept scalar integer tensor elements without
coercing floating or boolean tensors. Regression tests cover tensor vectors,
negative indices, alias duplicates and rejection of noninteger types.

### Transfer BO mixed-domain consistency

RGPE and TAF candidate helpers share categorical assignment resolution,
using the existing mixed-domain validation and bounded enumeration. The
categorical_values shortcut determines both target GP categorical columns
and the discrete optimizer assignments. Explicit legacy joint assignments
remain supported without expanding restricted combinations. Validate finite
bounds, assignment values and observed tuple membership before fitting;
retain separate ranking-weight and acquisition mathematics. Regression
coverage checks legacy and shortcut calls through both proposal paths.

### Classification registry name parity

Classification model IDs and exported class names now resolve to the same
existing registry entry in direct acquisition compatibility checks, component
selection and workflow recommendation. Preserve ID precedence and unknown
model errors; do not introduce additional model constructors or metadata
tables. The regression test iterates the complete classification registry
and compares both spellings for predictive entropy and log expected
improvement, covering compatible and incompatible cases. This is static
contract coverage, not a new training or numerical validation claim.

### Study feature-index normalization and Phase 3 exit criteria

Study now delegates categorical feature-index normalization to the same
existing model validator used by encoded and mixed models. Preserve the
domain membership check, allow negative indices and integer tensor vectors,
and reject duplicates, floating-point indices and booleans. The regression
test exercises both canonical and legacy constructor names.

| Exit criterion | Implementation evidence |
| --- | --- |
| Q03: name resolution | Scalar optimizer case policy; model/acquisition builder identity; classification ID/class parity |
| Q04: shared capability resolution | Dispatcher and workflow use the same effective optimizer capability lookup |
| Q11: constructor ownership | Original callable resolution in Factory, Study and recommendation; no new model classes solely for naming |
| Conditional workflows | Explicit unknown/incompatible/conditional states; builder inventory and representative execution tests |
| Mixed domain contracts | Shared index validation, declared category vocabulary, native mixed defaults and transfer assignment validation |

The preceding revision `8257f91` passed all 30 returned CI jobs
([CI](https://github.com/tanakakao/robotorchan/actions/runs/49931691459))
and documentation links. The final Study normalization change and this
record require CI on the new head. A successful final run and PR review
are the exit gate; no exhaustive runtime compatibility claim is made.

Phase 4 owns cross-feature runtime interoperability and evidence-based
deduplication (Q05–Q06). Numeric stability, performance, usage documentation
and release evidence remain in Phases 5–8. Do not add more constructor
abstractions or reopen completed feature projects without a concrete defect.

## Phase 4: interoperability and evidence-based consolidation

Baseline: Phase 3 merged at `a5ea608`. Q05 starts with the two finite
temporal fidelity optimizers. They share legal sampled pools and
affordable signed-utility scoring, including expected versus reservation
cost. Keep separate candidate-level and output-level assignments, expanded
row feasibility, returned fidelity semantics, and mask restoration.
Regression coverage exercises negative utility, error restoration and
existing joint scenario/mixed/budget contracts. Q06 also adds an ordinary
physics mean + mixed multi-fidelity GP + native qLogEI + constrained joint
sampling contract; this is not a temporal-only workstream.

Further work: review other representative cross-feature combinations,
including causal/physical composition where mathematically valid,
ordinary mixed and constrained acquisitions, and the boundaries of
specialized optimizers. Do not claim support for the Cartesian product
or create new wrappers simply to force interoperability.

### Transfer proposal contracts and cross-feature native composition

RGPE and TAF shared target validation (observation count remains three and
two respectively), including strict positive integer search counts.
Keep target fitting, LOO ranking, acquisition construction, native
optimization and sequential fantasies in their respective implementations.

Add runtime coverage for the existing GP-SCM mechanism_factory with a
physical mean, excluding direct outcome interventions from mechanism
training and preserving differentiable conditional prediction and do
semantics. This is not observational causal identification. Also exercise
a mixed RGPE posterior with native qLogEI, fixed context, an interpoint
constraint and joint Sobol search. The test composes existing model and
optimizer interfaces; no new public classes or special optimizers.

Previous revision `1afb751` passed 30 CI jobs and documentation links.
Current changes require CI; runtime claims remain limited to tested
combinations.

### Q07 numerical follow-up discovered during Phase 4 CI

Revision `3bce2b8`: Python 3.12 and 3.13 both failed the existing native
KroneckerMultiTaskGP / scalarized qLogEI optimization smoke test with
BoTorch OptimizationGradientError (NaN gradient; float64). Python 3.11
stopped at a formatting error in the new GP-SCM test. Other reported
jobs and documentation links passed. See
[CI 49940275010](https://github.com/tanakakao/robotorchan/actions/runs/49940275010).

Keep the same model, acquisition and native optimizer in the smoke test,
with explicit numerical differentiation (with_grad=False) and a fixed
sampler/initialization seed. Check finite acquisition values at and near
an observed input, plus feasible finite candidates. This is an explicit
workaround for interoperability testing, not a fix for the underlying
Kronecker posterior autograd instability. No automatic fallback or
model behavior change is introduced. Q07 must investigate reproduction,
root decomposition / coincident-input gradients, and gradient-based
optimization in Phase 5. Latest CI remains required.

### Phase 4 CI follow-up: native Kronecker and ALEBO boundary contracts

CI 49942629255 reproduced NaN acquisition values at a training coordinate
on all three Python versions (neighboring probes were finite). The
upstream BoTorch 0.18.1 Kronecker posterior constructs a joint train/test
root using linear_operator cat_rows; coincident inputs make that joint
prior singular. This is a suspected numerical mechanism, not yet an
isolated root-cause proof. Numerical differentiation alone cannot fix it.
Keep native gradient optimization in a noncoincident interval and record
the exact observed-input value/gradient regression as a narrowly scoped
conditional xfail for Q07. Do not mask infinities or unrelated exceptions.
The earlier numerical-differentiation workaround is superseded. Full-domain
Kronecker gradient optimization remains unverified and Q07 remains open.

Python 3.13 also exposed ALEBO optimizer output failing strict polytope
membership. Repair only a small normalized boundary residual (1e-6 or
dtype precision allowance) by radial contraction in embedding coordinates;
recompute acquisition value at the returned point. Reject larger or
nonfinite violations. Direct project() retains its strict contract, and
no original-space clipping or unsupported constraint mapping is added.
Tests inject small and material violations and check metadata/value parity.

### Projected acquisition and sequential pending contracts

Previous revision `a9d5ab6` passed all 30 CI jobs and documentation links;
the documented Q07 coincident-input regression remains conditional xfail.
REMBO, HeSBO and BAxUS previously wrapped public-space acquisitions but
inherited the default pending setter without forwarding greedy pending
points to the actual acquisition. Share their existing projection adapter,
preserving each embedding and BAxUS trust-region lifecycle. Forward only
new embedded pending points after projection, preserve existing public
pending, restore on success and exception, and preserve log-space metadata.
Explicitly reject one-shot acquisitions whose auxiliary variables are not
handled by these wrappers. ALEBO operates on an embedded-space acquisition
directly and retains its separate polytope contract.
Cover real native qLogEI sequential q=2 and injected optimizer success/error
for each strategy; no new public APIs. Do not map arbitrary input constraints
into embedding coordinates or claim one-shot support without a dedicated
mathematical mapping.

### SearchStrategy shared bounds contract and Phase 4 exit gate

Revision `d1515a5` passed Python 3.12 and 3.13 runtime suites and
27 other CI jobs in total including package and benchmarks (29/30
successful jobs overall); Python 3.11 stopped at two import-order
violations. Documentation links passed. Correct the exact import order.
SearchStrategy now delegates bounds validation to the existing shared
backend runtime helper, so nonfloating and nonfinite bounds are rejected
before strategy-specific geometry or optimization. Preserve the defensive
copy and public shape contract. Tests cover integer, NaN and infinite bounds.

Phase 4 exit: Q05 evidence-based consolidation of fidelity scoring,
transfer validation, projected acquisitions and bounds validation;
Q06 representative native combinations across mixed, physics, causal,
contextual, transfer, joint constraints and embedding pending semantics;
ALEBO boundary repair with score/coordinate parity. No exhaustive
Cartesian-product support is claimed. Arbitrary embedded-space mapping
of public constraints and unsupported one-shot combinations remain
explicit boundaries. The observed-input Kronecker NaN is tracked under
Q07 for Phase 5; the conditional xfail is not evidence of a numerical fix.
Require green CI on the final head, documentation links and mergeability
before declaring this phase complete. No further abstraction solely for
uniformity is required.

## Phase 5 — numerical stability (Q07)

Phase 4 merged as `3ff38fc`; final CI 30/30 successful, 5671 passed,
19 skipped and one known conditional xfail on each Python version.

Initial scope and acceptance gates:
1. Exact / variational / structured GP covariance, factorization, repeat
   observations, near-zero noise, gradients, dtype and transform consistency.
2. Non-Gaussian likelihoods, classification and ordinal probabilities:
   finite log probabilities and well-defined normalization in extreme tails.
3. Acquisition values, gradients, log-domain computations, costs and weights:
   preserve mathematical semantics, not blanket nan_to_num or clipping.
4. Optimizers and workflow: explicit invalid-input failures, feasible
   candidates and state integrity; native backend behavior retained.
5. Representative independent numerical references and CI regressions;
   distinguish upstream limits, documented workarounds and actual fixes.
   Phase 6 owns quantitative scalability / memory benchmarking.

First implementation: upstream BoTorch 0.18.1 Kronecker posterior calls
linear_operator 0.6.1 cat_rows; its scalar root_decomposition takes sqrt
without Cholesky jitter. A zero/negative-roundoff Schur complement is a
plausible mechanism for the coincident-point NaN. The dependency-native
regression remains xfail. Introduce explicit model-level exact posterior
mode using the public GPyTorchModel.posterior method, not monkey patching,
input perturbation or candidate-dependent switching of base-sample shapes.
Default native path remains unchanged. Compare exact full posterior
covariance and mean against a direct conditioning reference and test native
qLogEI optimization across observed points. The additional mode requires
CI verification; it does not repair upstream structured sampling.

Separately fix empirical context mass normalization by scaling before
summing, preserving ratios even when the original finite masses overflow
their sum. Test float32/float64 exact and Monte Carlo scale invariance.

### Phase 5 initial CI follow-up

Revision `4b1eb9b`, CI 49950604225: Python 3.12 and 3.13 each had
5676 passing tests, 19 skipped, one known xfail, and one failure of the
strict upstream constructor-signature test. New exact posterior reference,
observed-point gradient, optimization and contextual normalization tests
passed. Python 3.11 stopped on a redundant blank line in multitask.py.
All other 27 jobs and documentation links passed.

Retain the explicitly documented keyword-only posterior_mode extension
rather than hide it in kwargs. Check all original upstream argument names,
kinds and defaults without relaxing any of those contracts; permit only
this one extension. Make it explicit in MixedKroneckerMultiTaskGP too,
forwarding unchanged to the parent. No additional posterior algorithm or
fallback is introduced. The upstream native xfail remains open.

### Phase 5: standard exact and variational GP fit

Revision `03449c6` passed all 30 CI jobs and documentation links.
BoTorch native SingleTaskGP MLL fitting stays unchanged. Add a seeded
sampler regression for repeated training coordinates with small known
observation noise in float32 and float64, including gradients.

SingleTaskVariationalGP previously used TensorDataset on the leading
axis, which does not represent observations for batched GPs, and called
backward on the unreduced ELBO. Iterate shuffled indices on axis -2,
retain the full num_data, and sum independent batch ELBOs. Validate
integer epochs, batch_size and num_data, finite positive learning rate
and transformed data. Refuse nonfinite loss/gradient before Adam.step
and restore caller training modes on failure; do not claim rollback of
earlier successful updates or a finite post-update guarantee. Cover
batched and multi-output native SVGP, invalid settings, injected loss
and gradient failures. No changes to the native exact MLL algorithm,
variational inference objective, or inducing-point allocation.

### Phase 5 variational fit regression correction

Revision `e12ba84`, CI 49954524065: each Python suite reported
153 failures, 12 setup errors, 5526 passes, 17 skips and the known
Kronecker xfail. Seven additional notebook/case-study/benchmark jobs
failed. Most failures came from indexing the observation axis of a
one-dimensional classification label tensor. Binary, ordinal, reduced
and block-design classifiers inherit the fit method but can supply
scalar targets without an output axis. Normalize only that missing
axis based on input/target shape, then index observations consistently
and squeeze only the normalized singleton output dimension. This
also preserves a singleton final minibatch as a vector of length one.

Two tests expected the existing num_data validation message; retain its
prefix while adding integer validation. The two newly added batched
and multioutput tests completed fit but failed because GPyTorch's
approximate GP call did not invoke the registered forward pre-hook.
Record targets at the actual ELBO invocation instead and assert the
full observation count and each minibatch shape. Extend binary
regression tests to include singleton final minibatches. Keep all
nonfinite loss/gradient protections and native ELBO semantics.
No further algorithm changes until this cross-family regression is
verified by CI.

### Phase 5: stable ordinal likelihood and Gaussian marginalization

Revision `1d48c6d` passed all 30 CI jobs and documentation links.
Direct CDF subtraction and a tiny-probability floor made ordered-probit
training lose rare-class gradients in the Gaussian tails. Evaluate
interval log masses as logPhi(a) + log(-expm1(logPhi(b)-logPhi(a))),
reflecting positive-tail intervals before evaluating the CDF. Reuse
the same computation for analytic Gaussian marginal probabilities.
Use log masses directly in expected-log-likelihood quadrature;
retain public probability normalization and the fixed ordered thresholds.
Label-noise ordinal models must keep their observation transition:
compute the channel marginal in log space, retaining the previous
finite training penalty for structurally impossible observed labels.
Tests compare extreme log masses with SciPy, require useful finite
gradients in float32/64, and check a zero-column confusion matrix.
No arbitrary clipping of rare but possible class probabilities.
Representability of nearly identical cutpoints at arbitrarily extreme
latent magnitudes is not guaranteed.

### Phase 5: robust observation fit safety

Revision `fc8c840`, CI 49957847927: Python 3.12/3.13 and 27 other
jobs succeeded, documentation links succeeded; Python 3.11 failed
only import order. Apply the exact Ruff import order correction.

Reuse the existing robust observation fit mixin for both ordinary
and annealed contamination training steps. Check scalar loss and
gradients before Adam.step, restore training mode on failure and
retain the existing restoration of the original inlier scale.
Require finite Student-t degrees of freedom, contamination scales
and ELBO beta; require integral training counts and finite learning
rates. Student-t and contamination likelihood objectives and native
posterior behavior stay unchanged. Inject nonfinite losses/gradients
into both model families and warmup, verify no update and mode/scale
restoration. Earlier successful steps are not rolled back. The
native Kronecker numerical defect remains tracked separately.

### Phase 5: acquisition and robust objective arithmetic

Revision `0bf6d76` passed CI and documentation links.
Joint Gaussian entropy previously accepted negative-definite even-order
covariances because positive determinant does not imply positive
definiteness. Validate finite symmetry and use Cholesky log determinant
with the existing caller-configured jitter, no automatic jitter change.
Test invalid covariances and near-singular valid gradients.

Finite particle Bayes updates remove common log prior and likelihood
offsets before addition and use log_softmax for normalization. A huge
common finite prior previously erased ordinary likelihood differences.
Zero mass remains excluded; mask zero linear weights before logarithms
to avoid inactive-component NaN gradients. Test float32/64 shift
invariance and active-weight gradients.

Taguchi S/N ratio computes log mean squared loss or log mean reciprocal
squared loss without materializing squares. Preserve both original
epsilon floors, target semantics and reduction axis; handle zero-only
scenario batches without undefined backward. Test large finite inputs
and zero gradients. Residual subtraction itself can still overflow
when inputs and targets have extreme opposite signs. No risk-definition
change, no clipping of acquisition scores or implicit optimizer fallback.

### Phase 5: optimizer numerical boundaries

Revision `76d851e` passed CI and documentation links.
Sampling argmax previously accepted NaN and positive infinity. Reject
them explicitly; negative infinity remains valid log zero utility,
including deterministic tie selection when all scores are -inf.
Validate finite candidate pools and fixed coordinates within bounds;
preserve scalar and per-q fixed values on the continuous path.
Reject unrepresentable bound widths before native or derivative-free
search rather than allow overflowing affine coordinates.

Shared constraint evaluation now rejects nonfinite candidate coordinates,
linear residuals before relu/abs, and overflowing total violation.
This prevents positive infinite inequality residuals from appearing
feasible and NaN violations from leaking into strict penalty checks.
No tolerance change, implicit candidate clipping, score substitution,
or native backend algorithm change. Regression tests cover sampling
methods, invalid scores, fixed coordinates, finite bound widths and
intra/interpoint linear equality/inequality residual overflow.

### Phase 5: cost-rate numerical stability and sampling format

Revision `a2e3728`, CI 49969545398: Python 3.12/3.13 and all
27 other jobs passed; Python 3.11 stopped only at Ruff formatting
of the fixed-feature condition. Documentation links passed.
Apply the formatter's exact conditional layout.

TemporalCostAwareAcquisition previously computed linear utility times
the discount divided by the raw sum of costs. Finite costs can sum
to infinity, and the discount may underflow even when the final
rate is representable. Share the log-rate expression with the
existing log-utility mode. For positive utility exponentiate the
complete log value; at zero retain the linear derivative through
two half-rate factors, avoiding log(0) and 0 * inf. Test large
finite costs, underflowing discounts, and zero-utility gradients.
No change to cost, arrival-delay, or utility semantics; true
unrepresentable output rates or derivatives are not guaranteed finite.

### Phase 5: classification entropy boundary and exit preparation

Revision `8a79969`, CI 49971908755: all 30 jobs and documentation
links succeeded; Python 3.12 reported 5749 passes, 19 skips and one
known conditional Kronecker xfail. The classification entropy audit
found that xlogy(0, 0) has a finite forward value but can yield NaN
gradients. Share one internal entropy calculation across the base
classification mixin, standard binary, multiclass, ordinal models
and classification acquisitions (including joint qBALD).
Preserve exact Shannon entropy, use the ordinary derivative for
positive probabilities and explicitly adopt zero backward at exact
zero (the mathematical derivative is singular there). This does not
recover gradients lost in saturated likelihoods or avoid all joint
label product underflow. No new public API. Test exact zero/positive
entropy gradients and saturated qBALD against reference values.
Other direct entropy overrides remain a follow-up audit item.
Require green CI and document the native Kronecker limitation
before Phase 5 exit. Performance measurement belongs to Phase 6.

### Phase 5: cross-family entropy completion and exit review

Revision `072d55e` passed all 30 CI jobs and documentation links.
The shared zero-probability entropy convention is now also used by
binary/multiclass/ordinal DeepGP, binary and multiclass calibration,
non-GP adapters, classification ensembles, forecast results and
reliability fallback. No new model or acquisition classes. Ensemble
weights are max-scaled before native normalization to preserve
finite relative weights whose sum would overflow. Tests cover
float32/64 saturated weighted ensemble moments and gradients,
forecast mutual information and reliability at exact zero probabilities.

Q07 acceptance review (pending CI on final head):
- GP covariance/posterior: native exact-GP repeated-input and small
  noise references, explicit exact Kronecker posterior with independent
  conditioning and full-interval qLogEI; native Kronecker limitation
  remains documented and separately tracked.
- GP training: batched/multi-output and scalar-label variational fit,
  strict learning settings and nonfinite loss/gradient checks; robust
  Student-t and contamination warmup use their existing shared fit path.
- Classification: stable ordered-probit log likelihood, label transition
  channel, entropy boundary convention across core and extension paths.
- Acquisition/objective: Gaussian entropy positive definiteness,
  particle weight updates, context/ensemble weight scaling, Taguchi
  S/N ratio and discounted cost rate; preserve existing definitions.
- Optimizers: finite bound widths, sampled scores/fixed features and
  constraint residuals; native BoTorch solvers unchanged.
- Regression: representative independent formulas, float32/64 tests,
  gradients, negative tests, full CI and notebook/benchmark checks.

The remaining dependency-native Kronecker xfail is not a fixed bug;
the explicit exact posterior is an alternative, not a silent fallback.
The suspected root-decomposition mechanism is not a proven root cause.
Zero-probability entropy uses a documented finite gradient convention,
not the singular mathematical derivative at zero. Fail-fast training
does not roll back prior optimizer steps; true unrepresentable
quantities are not guaranteed finite. No universal stability claim
across all model/acquisition combinations or dtype/device settings.
Phase 6 owns performance and memory measurements, including native
versus exact Kronecker tradeoffs. Require final green CI and no
conflict before closing Phase 5 with this known upstream limitation.

## Phase 6 — performance and memory (Q08)

Phase 5 merged as `2a5f37e`; final CI 49976388872 passed 30/30,
5756 tests per Python version, 19 skips and one known Kronecker xfail.

Scope: (6.1) measurement inventory and paired baselines; (6.2) fit,
posterior and cache; (6.3) acquisition and MC batch evaluation;
(6.4) optimizer and constraint cost; (6.5) memory and dtype;
(6.6) import, factory and Study overhead; (6.7) final evidence and
regression review. Work on measured bottlenecks in any order; reuse
existing profiler, optimization/acquisition benchmark and isolated
temporal RSS measurement where appropriate. Python tracemalloc peak
does not measure native tensor allocation; do not treat it as RSS.
Record device, dtype, versions, thread count, seed, warmup, repetitions,
problem size, numerical agreement and timing distribution. No fixed
wall-clock CI threshold or broad cache/approximation changes without
evidence. Compare native versus exact Kronecker on noncoincident
inputs; keep the known coincident native defect separate from speed.

First measured hotspot: inter-point linear residual coordinate gather.
Replace Python per-term indexing, device-to-host list and stack by
flattened coordinate index_select, validating both index axes first.
Preserve duplicates, dtype, arbitrary leading batches, noncontiguous
inputs and gradients. The flatten may copy noncontiguous inputs;
speedup is not guaranteed for every layout or device.

Local tensor-only paired microbenchmark, Linux x86_64, PyTorch
2.10.0+cpu, float64, one thread, q=8, d=32, seed 17,
4 warmups, 25 alternating repetitions, numerical parity:

| Population | Terms | Reference median ms | New median ms |
|---:|---:|---:|---:|
| 4096 | 128 | 3.197 | 1.557 |
| 4096 | 16 | 0.317 | 0.229 |
| 128 | 128 | 0.322 | 0.077 |
| 4096 | 512 | 24.859 | 14.088 |

These timings measure the arithmetic/gather kernel (including new
index checks), not end-to-end optimization, memory savings or package
runtime. BoTorch and GPyTorch are unavailable locally. Add a standalone
paired benchmark using the actual package residual implementation
and correctness tests; run package CI before accepting the change.
Reproduce with `python benchmarks/ci_validation/quality_constraint_performance.py`.

### Phase 6: measurement correctness and initial CI follow-up

Revision `2576409`, CI 49979043478: Python 3.12/3.13 and 27 other
jobs passed; Python 3.11 stopped at six Ruff B023 diagnostics in
the paired benchmark's loop-local functions. Bind the workload
arguments explicitly. Documentation links passed.

The existing acquisition and optimizer benchmarks timed asynchronous
CUDA launches before synchronization. Synchronize the input CUDA
device immediately before and after the timed work; keep CPU behavior
and metric schemas unchanged. This is single-device CUDA timing, not
multi-device synchronization. GPU tests are conditional on CUDA
availability; no GPU performance figures are claimed. Reuse the final
constraint violation for feasibility instead of evaluating user
constraint functions twice in benchmark reporting (outside optimizer
timing). Test the exact invocation count and unchanged report.

Additional local CPU tensor-only screening of intra-point advanced
indexing versus index_select (PyTorch 2.10.0+cpu, float64, one thread,
q=8, d=32, seed 17, 4 warmups, 25 alternating repetitions):

| Population | Terms | Advanced indexing median ms | index_select median ms |
|---:|---:|---:|---:|
| 4096 | 16 | 3.3632 | 2.6745 |
| 4096 | 32 | 7.1999 | 8.3145 |
| 128 | 16 | 0.0522 | 0.0331 |
| 4096 | 4 | 0.7609 | 0.3624 |

Identical outputs in all four cases. Mixed timing results do not justify
an unconditional intra-point change. Retain the existing implementation.
This screening does not measure full optimizer runtime or peak RSS.

### Phase 6: GP posterior comparison and format follow-up

Revision `a33625b`, CI 49981148786: 29/30 jobs passed, Python 3.11
lint passed but stopped at one formatter-only difference in the
constraint gradient reference test. Apply exact formatter output;
documentation links passed.

Move the existing cross-platform whole-process peak RSS helper from
the temporal benchmark module into the existing profiling module.
Preserve temporal usage and distinguish it from tracemalloc.
Add isolated native/exact Kronecker posterior performance evidence
with identical seeded data, initialization, fit iteration budget,
rank, dtype and query shapes. Noncoincident random 2D queries keep
the known native coincident-input limitation separate. Record
construction/fit, cold and repeated warm prediction and sampling,
finite shape checks, peak process RSS, and paired posterior mean
and variance differences. Different posterior sampling
representations do not imply identical seeded draws. RSS includes
imports and fitting; not isolated tensor memory or per-call RSS.
Report timing and numerical differences rather than impose noisy
speed thresholds. Use the existing Python 3.11 CI job for the
two bounded workloads and prior constraint microbenchmark;
no separate job or production model changes. No actual package
timing or memory result is claimed until the workflow executes.

### Phase 6: CI performance evidence and exact qBALD enumeration

Revision `615770e`, CI 49983153464: 30/30 jobs passed; Python 3.11
5766 passed, 21 skipped (including CUDA tests), one known xfail.
Documentation links passed. Actual package inter-point residual
benchmark (PyTorch 2.15.0+cpu, one thread, float64, 25 repetitions)
confirmed median speedups of 2.60x, 1.76x, 5.34x, and 2.45x in
the four original workload strata respectively.

Kronecker isolated CPU comparison, same seeded model construction
and fit budget, q=4, 32 Sobol samples, five warm repetitions:

| n | Tasks | Mode | Fit ms | Warm prediction ms | Warm sampling ms | Peak RSS bytes |
|---:|---:|---|---:|---:|---:|---:|
|16|2|native|218.693|2.853|1.543|548818944|
|16|2|exact|194.298|1.331|0.184|544886784|
|64|4|native|250.953|3.086|2.751|565153792|
|64|4|exact|251.013|1.579|0.215|552169472|

Maximum absolute mean differences: 4.66e-15 and 1.19e-13;
maximum marginal variance differences: 2.4563e-3 and 2.2918e-4.
These are small-workload measurements, not a universal performance
ordering. Variance discrepancy needs an independent diagnostic;
do not assert native variance parity or switch the default.
RSS is the whole process high-water mark, not posterior allocation.

Next measured hotspot: qBALD exact conditional joint probabilities.
Replace the expanded gather and product over label tuples by successive
outer products. Keep the same enumeration order, conditional label
independence assumption, posterior Monte Carlo samples, entropy
formula, pending points, and C**q <= 256 cap. The largest forward
gather tensor had q times as many elements as the final joint
tensor. Partial products are still retained by autograd; this
does not measure total peak memory or make enumeration polynomial.

Local tensor-only paired measurement (PyTorch 2.10.0+cpu, Linux
x86_64, float64, one thread, seed 17, 32 samples, 3 warmups and
15 alternating repetitions):

| Batch | q | Classes | Reference median ms | New median ms |
|---:|---:|---:|---:|---:|
|64|8|2|19.79483|1.73291|
|256|4|3|10.27449|1.83466|
|16|2|2|0.07116|0.02299|
|64|1|2|0.03511|0.00328|
|64|4|4|9.88006|0.85397|

All five outputs agree within torch.testing.assert_close tolerances.
This measures enumeration only, not model posterior sampling or full
qBALD latency. Add actual-package paired benchmark to the existing
CI measurement step, and forward/gradient parity tests across binary,
multiclass, q=1 and maximum enumeration size, float32/64 and multiple
leading batch dimensions. No new public API.

### Phase 6: redundant constructor snapshot copies

Revision `197e8a0`, CI 49985411188: all 30 jobs and documentation
links passed. Python 3.11: 5774 passed, 21 skipped, one known xfail.
qBALD actual-package paired CI enumeration timings (ms, reference
versus current, in the original workload order): 23.845/3.238,
7.720/1.344, 0.05386/0.02199, 0.03151/0.003305, 5.969/0.642.
This confirms speedups of 2.45x to 9.53x for enumeration, not the
entire acquisition evaluation.

The standard GP wrappers preserve original inputs by cloning before
upstream initialization; RawDataMixin then clones those already
independent tensors again. Preserve the first pre-transform snapshot,
transfer ownership at buffer registration only for explicitly audited
constructor-local detached clones. Keep default defensive copying for
arbitrary callers. Apply to standard exact/mixed/multitask/Kronecker,
variational, pairwise, latent Kronecker and binary GP/DeepGP label
snapshots. No change to model fitting, transforms, native train data,
buffer persistence, dtype/device behavior or public constructor API.
Other specialized wrappers remain on default defensive copy until
their ownership is audited.

Local PyTorch 2.10.0+cpu, one thread, float64, three warmups and
15 alternating repetitions, two input tensors (n,d) and (n,1),
copy-only median timings:

| n | d | Two copies ms | One copy ms | Avoided copy bytes |
|---:|---:|---:|---:|---:|
|4096|32|0.0561|0.0279|1081344|
|65536|32|5.7600|4.0426|17301504|
|262144|32|37.9523|18.7954|69206016|

The avoided payload is one full temporary snapshot, not a measured
peak RSS reduction or persistent model memory reduction. Constructor
wall time may be dominated by native fitting or transforms.
Regression covers direct buffer identity, replacement, isolation
from source mutation and transformed standard model provenance.
Full package verification remains CI-dependent.

### Phase 6: mixed input transform and cold import screening

Revision `0eecc7b`, CI 49989516895: 30/30 jobs passed; Python 3.11
5778 passed, 21 skipped, one known xfail. Documentation links passed.
Raw constructor snapshot provenance and existing conditioning/fantasy
contracts passed. The private owned-snapshot option does not change
the default defensive copy behavior.

Mixed-domain one-hot encoding previously sliced every continuous
feature individually and concatenated all columns. Group adjacent
continuous features in one slice while preserving raw-column order,
declared category order, strict unknown-category checks and gradients.
This benefits models using the common one-hot transform, not the
native categorical-kernel path. No caches or new constructor options.
Local screening of equivalent tensor operations, PyTorch 2.10.0+cpu,
float64, one thread, seed 17, 3 warmups, 15 alternating repetitions:

| n | d | categorical columns | Old ms | Grouped ms |
|---:|---:|---:|---:|---:|
|4096|64|3|0.9252|0.3790|
|128|512|3|1.5896|0.0954|
|4096|8|3|0.2522|0.2296|
|128|32|32|0.4932|0.4586|

Outputs were bitwise equal. This screening measures slicing,
encoding, validation and concatenation, not end-to-end model
latency. The actual-package benchmark retains vocabulary handling.
Six regression cases cover unsorted, boundary/adjacent, all-category
layouts, multiple leading dimensions, noncontiguous tensors,
declared unobserved codes, unseen categories and input gradients.

Start 6.6 with isolated cold import screening for torch, BoTorch,
root robotorchan and five public subpackages. Record import wall
time, module count and Linux/macOS process peak RSS without importing
extra benchmark modules inside the timed worker. One process per
module is screening only, not a repeatable speed ranking; repeat
relevant strata before optimizing package imports. Add to existing
CI evidence step; no new workflow job or runtime dependency.

### Phase 6: scalar Gaussian density and lint follow-up

Revision `647fc97`, CI 49993508123: 29/30 jobs passed; Python 3.11
stopped at two RUF024 lint diagnostics for mutable list values in
dict.fromkeys. Replace both by immutable tuples, retaining the same
categorical vocabulary. Documentation links passed. The new CI
one-hot and cold import measurements were not reached.

For particle information gain at q=1, evaluate the normal log
density directly using the existing Cholesky factor and draws.
Keep positive-definiteness validation, hypothesis masks, weights,
group handling, conditional entropy and sampling unchanged.
The multivariate path remains unchanged for q>1. This is the same
Gaussian density, not a change to the Monte Carlo estimator.
Local CPU tensor-only measurement of the density operation with
PyTorch 2.10.0+cpu, float64, one thread, seed 17, four warmups,
15 alternating repetitions, torch.testing.assert_close parity:

| Batch | Hypotheses | Draws | MVN median ms | Scalar median ms |
|---:|---:|---:|---:|---:|
|16|8|32|0.40055|0.08449|
|16|32|64|25.27449|13.55666|
|4|64|64|22.57792|14.34972|
|1|4|16|0.17225|0.02967|

Speedup measures log-density evaluation only, not acquisition or
GP prediction. Pairwise hypothesis complexity remains quadratic.
Add float32/64 and multiple leading batch gradient/value parity
tests and actual-package paired benchmark in existing CI step.
No change to public API, no peak memory claim.

### Phase 6: verified one-hot and scalar density results; factory overhead

Revision `45f2441`, CI 49995762241: 30/30 jobs passed; 5788
passed, 21 skipped, one known xfail on Python 3.11; docs passed.
Actual-package one-hot medians (old/new ms): 1.2592/0.5459,
1.8101/0.1562, 0.3778/0.3847, 0.8046/0.8156. High-dimensional
benefits confirmed; small/all-category workloads roughly unchanged.
Scalar Gaussian density medians (old/new ms): 0.4578/0.1040,
36.4884/23.3006, 33.6854/23.3873, 0.2525/0.03959.
These are component-level timings, not whole acquisition/model speed.

Cold import screening (one fresh process per module):

| Module | Seconds | Loaded modules | Process peak RSS bytes |
|---|---:|---:|---:|
|torch|1.0652|1145|300961792|
|botorch|1.1877|1366|321019904|
|robotorchan|0.0314|143|16764928|
|robotorchan.models|2.3417|2899|459423744|
|robotorchan.acquisition|2.3315|3055|463495168|
|robotorchan.optim|2.3966|3155|466096128|
|robotorchan.study|2.4888|3172|466563072|
|robotorchan.workflow|2.3581|3164|466501632|

Avoid broad lazy-import refactoring based on one measurement per
module. Built-in constructor inventories were rebuilt on every
name lookup, scanning public model exports and acquisition modules.
Cache the existing private discovery result lazily for the process
lifetime; retain original constructors, registry completeness
validation at first discovery and separate builder resolution.
No instance caching, no caching of fit results or arbitrary custom
callables. Built-in registry/export mutation after discovery is
not a supported registration interface; tests clear private caches
when checking discovery. Add paired warm-import discovery/lookup
benchmark and cache-hit regression tests. Study also avoids
rebuilding a Tensor per returned candidate solely to check integer
coordinates: the already converted Python float is checked directly.
The existing domain and feasibility validations remain in place.
No new public API or claimed end-to-end speedup before measurement.

### Phase 6: sampling result storage and opt-in acquisition batching

Revision `4fcf1c1`, CI 49998380702: 29/30 jobs passed; Python 3.11
lint passed and stopped at a formatter-only assertion layout in
test_model_factory. Apply exact formatter output. Docs links passed.
Factory benchmark was not reached.

Sampling best-candidate and score scalar indexing retained backing
storage of the whole candidate and score tensors. Local CPU check
(PyTorch 2.10.0+cpu, float64, 65536 x 4 x 32) measured storage sizes:
selected candidate view 67108864 bytes vs cloned result 1024 bytes;
score view 524288 bytes vs cloned scalar 8 bytes. These are backing
storage sizes, not measured RSS or peak memory. Clone only the
selected batch and score; values, first-index tie breaking and
negative-infinity handling remain unchanged.

Add optional batch_limit to the existing random/Sobol backend and
shared selection helper, forwarded via existing optimizer_options.
Default remains a single acquisition call. Split the outer
candidate axis only, preserve all q points and the seeded candidate
pool, check score count per chunk and all scores for nonfinite
values before selecting the global argmax. This bounds per-call
acquisition intermediate size, not the full pool or constraint
screening memory. Stochastic/batch-dependent acquisitions may
change values under splitting, so it is opt-in. No automatic
chunking, no new backend or class. Tests cover storage independence,
seeded joint q-batch and fixed features, tail chunks, first -inf tie,
invalid limits and invalid scores in later chunks.

### Phase 6: sampling formatter follow-up and end-to-end evidence

Revision `a569a82`, CI 50000415697: 29/30 jobs passed, Python 3.11
lint succeeded and formatting stopped at one split call in the
negative-infinity tie regression test. Apply the exact formatter
output. Docs links passed; factory performance evidence was not
reached. Python 3.12/3.13 test jobs passed.

Verify optional outer-batch splitting with a real SingleTaskGP
and native qLogExpectedImprovement, fixed Sobol QMC base samples,
q=2 and uneven chunks. Compare all scores, selected maximum and
re-evaluation of the returned candidate. Do not generalize parity
to batch-dependent or resampling acquisitions.

Add an isolated full versus chunked end-to-end CPU benchmark:
128 training rows, four features, q=4, 4096 Sobol candidate
batches, 64 MC samples, fixed seeds, same three-iteration fit
budget and three proposal repetitions; full evaluation versus
batch_limit=128. Measure wall time including candidate generation
and evaluation, final candidate/score storage sizes, whole-process
peak RSS before and after proposals, and numerical differences.
The RSS high-water mark includes imports, fit and all repeats;
it is not a per-call allocation measurement. The paired comparison
is diagnostic, without wall-clock or RSS pass/fail thresholds.
No actual package results are asserted until the workflow runs.

Remaining completion gate: successful CI and documentation links,
factory and sampling benchmark evidence, review of known native
Kronecker variance discrepancy and bounded performance conclusions.
No broad new model classes, cache schemes, or automatic approximate
optimization are required for this quality phase.

### Phase 6: final evidence and completion assessment

Revision `d0cfe2b`: CI 50002445455 completed successfully (30/30
jobs); documentation links 50002445491 passed. Python 3.11:
5800 passed, 21 skipped, one existing xfail. Ruff lint and
format passed (2105 files). No new unexpected failures.

Factory warm-import name lookup, 25 repetitions of 100 lookups
each, median seconds per lookup:

| Constructor | Uncached discovery | Cached resolution |
|---|---:|---:|
|SingleTaskGP|7.758549e-5|7.621e-8|
|qLogExpectedImprovement|1.7103741e-4|5.448e-8|

These are constructor-resolution measurements only. The first
discovery still validates registry coverage, and cached lookup does
not cache model instances, fits, or acquisitions.

End-to-end sampling benchmark (same 128-row scalar GP, four
features, q=4, 4096 Sobol batches, 64 fixed MC samples, float64,
CPU one thread, seed 17, three proposal repetitions):

| Measurement | Full | batch_limit=128 |
|---|---:|---:|
|Median proposal ms|87.469597|79.784014|
|Fit ms|194.063248|189.831256|
|Peak RSS before proposal bytes|534749184|534614016|
|Peak RSS after proposal bytes|692117504|540512256|
|Returned candidate storage bytes|128|128|
|Returned scalar score storage bytes|8|8|
|Selected score|-2.0860045018976567|-2.0860045018976567|

Maximum absolute candidate difference and absolute score difference
were both zero. Whole-process peak RSS was 21.9% lower
(151605248 bytes, approximately 144.6 MiB) and the median proposal
time was 8.8% lower on this workload. This is not a per-call memory
measurement or guarantee for other workloads. Default one-call
behavior remains unchanged; chunking is opt-in.

Kronecker native/exact variance differences were reproduced:
0.002456282848500191 (16 rows, 2 tasks) and
0.0002291764276280972 (64 rows, 4 tasks). Mean discrepancies
were at most 8.45e-14. Independent dense conditioning tests
for exact mode (including mixed and observed locations) passed
in the same CI. The measured native variance discrepancy is not
a new Phase 6 regression, and its mechanism has not been
isolated. Do not assert parity or switch the default. The
existing upstream coincident-location gradient xfail remains
documented separately. Larger-scale mode ranking, upstream
diagnosis and GPU performance measurements are follow-up
research, not completed verification.

| Scope | Assessment |
|---|---|
|6.1 Measurement infrastructure|Paired timings, CPU process RSS, benchmark synchronization and evidence recorded|
|6.2 GP fit/posterior/cache|Raw snapshot ownership fixed; bounded native/exact comparison; no speculative GP cache|
|6.3 Acquisition and MC|Exact qBALD enumeration and scalar Gaussian density accelerated; numerical and gradient regression|
|6.4 Optimizer and constraints|Vectorized inter-point evaluation, single feasibility calculation, optional outer-batch splitting|
|6.5 Memory and dtype|Owned snapshots, independent selected result storage, isolated end-to-end RSS measurement|
|6.6 Import, Factory, Study|Cold import screening, cached built-in constructor discovery, reduced Study conversion overhead|
|6.7 Regression and conclusion|All 30 CI jobs passed, numerical references and measured limitations recorded|

Phase 6 implementation and bounded verification are complete at
`d0cfe2b`. Completion means the targeted measured improvements
and regression gate are satisfied, not that every algorithm or
hardware configuration is exhaustively optimized. Remaining
limitations: CPU-only measured results; CUDA timing tests skipped
on CPU runner; native Kronecker discrepancy and xfail; isolated
small-workload GP performance; no unconditional equivalence
for stochastic or cross-batch acquisitions; cold import screening
is not a statistically robust ranking. No changes to default
native posterior, model training algorithms or default sampling
evaluation. Keep follow-up research distinct from Phase 7
usability/documentation work. This conclusion is documentation-only
and requires the final revision documentation checks before merge.

### Phase 7: Q09 usability and public documentation

Start from merged Phase 6 (#2163). Keep performance follow-up separate.
The scope is all public packages, not only temporal or physics features.

- 7.1: map common task paths and public API roles using existing exports,
  registry metadata and coverage inventories; distinguish public helpers,
  constructors, meaningful builders, name resolution and stateful workflows.
- 7.2: document basic direct model, acquisition and optimization paths and
  the alternatives for mixed domains and scalar Study.
- 7.3: review specialist BO/AL paths, including high-dimensional,
  classification, constraints, fidelity/decoupled, preference, transfer,
  contextual, causal, temporal and physics workflows.
- 7.4: review representative executable examples and notebook entry points
  against these paths, fix demonstrated usability inconsistencies without
  gratuitous wrappers or API renaming.
- 7.5: check documentation navigation, example execution and existing
  API compatibility; record remaining gaps and final CI evidence.

Initial changes cover README navigation, the scalar joint-q BO quickstart
and existing mixed-domain alternatives. Basic/specialist/experimental
classification must not imply scientific maturity or a stability promise
without explicit evidence. No public exports removed and no runtime API
changed. The quickstart snippet is source-reviewed, not yet executed;
documentation link checks alone do not establish executable coverage.

### Phase 7: public namespace roles and executable documentation

Revision `69a35fe`, CI 50012208820: all 30 jobs succeeded;
Documentation links 50012208576 succeeded. The preceding failure
was one Ruff comment-spacing difference in the Markdown quickstart,
not a runtime error.

Re-read all 14 top-level initializers. Literal export counts in
package order (root, acquisition, benchmarks, causal, models,
objectives, optim, physics, reduction, semantics, study, temporal,
uncertainty, workflow): 1, 87, 128, 13, 161, 7, 81, 104, 14, 21,
9, 85, 4, 21 (736 entries; re-exports included). Document their
roles in the existing capability guide, distinguishing standard
entry points, specialist components, composition builders, named
resolution and support utilities. Do not label algorithms experimental
or promise stability solely from name or package membership.
This is a package-level navigation classification, not a stability
audit of every nested public symbol.

Review representative notebooks for mixed Study, multiclass AL,
decoupled BO, dynamic BO and physics. Replace redundant fixed-name
resolution in Notebook 65 and 92 with the original direct constructors;
retain the dedicated Factory/recommendation teaching notebooks.
No new wrappers, methods, acquisition aliases or algorithm changes.
Align the physics guide with the revised notebook.

Extend the existing documented-example integration test to run the
first two Python blocks from Quickstart itself and verify prediction
shape, finite values and joint candidate shape/domain. Use explicit
dtype instead of changing the process-wide default; isolate RNG in
the test. The two notebook JSON documents retain their cells and
metadata; execution and the new integration test await CI.

### Phase 7: validation and mixed-domain documentation follow-up

Revision `abdfc2a`: CI 50015241360 succeeded; the first page of
30 jobs all reported success. Documentation links 50015241335 and
Notebook schema validation 50015241408 also succeeded.
Python 3.11, 3.12 and 3.13 each reported 5801 passed, 21 skipped,
and one existing xfail. Ruff format reported 2105 formatted files.
Notebook 92 execution completion is individually confirmed.
Notebook 65 is in the default notebook list; its individual log
was not in the returned first page of jobs. The overall workflow
succeeded, but do not claim an individually inspected Notebook 65 log.

Correct the inconsistent integer-domain declaration between the
direct and reusable examples in the mixed-variable-space guide.
Replace the incomplete fragments with a self-contained mixed GP,
native qLogEI and the same continuous/integer/categorical domain
expressed in both forms. Execute both published blocks in the
existing integration test; verify finite scores and legal candidates,
not equality of independently optimized locations.
Align the unified workflow and optimizer API guides with the
actual dispatcher (including mixed GA, direct constraint arguments
and bounds-free variable_space calls).

The changes are documentation and integration tests only.
No new public names, wrappers or optimizer algorithms.
Phase 7 final acceptance requires the new test and final CI to pass.
The namespace classification is for navigation, not a universal
stability or experimental-status guarantee for every public symbol.

### Phase 8: Q10 packaging and release readiness

Phase 7 was merged in #2164, main `353f257`. Phase 8 starts
from the merged revision and does not publish a release or change
the version. Scope and exit gates:

- 8.1: inspect pyproject, installed distributions, release workflow,
  optional dependency contracts and documented compatibility.
- 8.2: reconcile extras and dependency error messages; validate
  metadata and installed-wheel public APIs outside the source tree.
- 8.3: exercise the same wheel on supported Python versions and
  Windows/Linux; record actual dependency versions and runtime results.
- 8.4: verify representative optional features with declared extras,
  sdist/wheel metadata and release validation consistency.
- 8.5: reconcile installation/release docs, changelog and final CI
  evidence; separate external Trusted Publishing configuration from
  repository readiness. No tag or release publication in this phase.

Initial source findings: RandomForestSurrogate, ExtraTreesSurrogate,
GradientBoostingSurrogate and HistGradientBoostingSurrogate recommend
a tree extra that did not exist. Define tree with scikit-learn;
do not make this an unconditional direct dependency. Causal extra
exists but was omitted from the installation table and package CI
extra checks. Existing package CI builds sdist/wheel on Ubuntu 3.11,
installs a wheel in an isolated venv, checks metadata, typed marker
and causal smoke. Core editable tests cover Python 3.11–3.13 on Linux.
There is no equivalent installed-wheel platform matrix in this CI.
The release workflow currently checks tag, ancestry, citation version,
build, metadata and limited wheel smoke. Preserve publishing controls.
Package metadata allows Python >=3.11; advertise tested versions
separately from the install resolver. Do not assume all allowed
dependency combinations or OSes have been tested.

Initial implementation extends the existing package job with a shared
installed-wheel smoke script: verify site-packages provenance, exact
version/Python/extras metadata, typed marker, all 13 public subpackages
and their declared exports, and a small fitted GP/native qLogEI/Sobol
workflow. Run it under isolated Python (-I), then install the built
wheel's tree extra and exercise RandomForestSurrogate. This verifies
the base resolver environment, not artificial absence of all optional
modules; transitive dependencies may already be installed.

Add a bounded platform matrix consuming the same wheel artifact from
the existing Ubuntu 3.11 package job: Ubuntu 3.12/3.13 and Windows
3.11/3.12/3.13. These jobs install CPU PyTorch and the wheel without an
editable install, run the shared smoke and pip check, and report actual
versions and platform. Skip this additional matrix for docs-only PRs.
The existing package job name and full core-test coverage are retained.
No successful platform execution is claimed before CI. This adds five
lightweight jobs, not five full-suite executions. Further optional
feature checks, release workflow reuse, and final acceptance remain.

### Phase 8: verified baseline and optional-feature/release follow-up

Revision `d3914f9`: CI 50025068493 and Documentation links
50025068476 succeeded. The first page of 30 jobs all succeeded;
the overall workflow conclusion is success. Package job
154208046817 individually confirmed base and tree smoke with
Linux x86_64, Python 3.11.18, torch 2.15.0+cpu and BoTorch 0.18.1,
installed in an isolated site-packages location. Both pip checks
passed. The five platform jobs are beyond the returned job page;
do not claim their individual runtime versions were inspected.
Record per-platform JSON artifacts in the existing matrix so
future validation can retrieve the individual evidence.

Extend the installed-wheel optional test to install the six runtime
extras together (tree, causal, dataframe, ngboost, cmaes,
fully-bayesian). Exercise RandomForest and NGBoost fits/posteriors,
NetworkX DAG roundtrip, Study ask/tell/DataFrame, real CMA-ES with
two generations and a SAAS constructor. Fully Bayesian NUTS is not
executed by this wheel smoke; retain the existing specialist CI
for that test. Combined-extra success does not certify every
independent dependency combination or every feature.

Reuse the shared base smoke in publish.yml after installing CPU
PyTorch and the wheel and running pip check. Keep tag, version,
citation, main ancestry, release event and protected publish
job/OIDC controls intact. No release event was triggered and the
publish workflow itself has not been executed. Documentation
describes the extra and platform boundaries. Final CI, individual
platform evidence and release readiness review are still required.

### Phase 8: platform and optional-feature acceptance evidence

Revision `0566da9`: CI 50027462049 and Documentation links 50027462092
succeeded. Core Python 3.11/3.12/3.13 each reported 5802 passed,
21 skipped and one existing xfail. The package job 154216440375
confirmed the combined runtime-extra smoke and pip check on Linux
Python 3.11.18, torch 2.15.0+cpu, BoTorch 0.18.1, GPyTorch 1.15.2.
Resolved extras: scikit-learn 1.9.1, NetworkX 3.6.1, pandas 2.3.3,
NGBoost 0.5.11, CMA-ES 0.13.1, NumPyro 0.22.0.

The five successful platform smoke reports are evidenced by artifacts:
Ubuntu 3.12 (17101774070), 3.13 (17103885699); Windows 3.11
(17103330866), 3.12 (17102864182), 3.13 (17102393721).
Artifact names and successful overall workflow were checked, not
the individual ZIP contents. These are CPU wheel smoke tests rather
than full Windows test suites.

Final packaging follow-up: compare wheel and sdist metadata with
pyproject, normalize dependency names/extras, verify pure Python
wheel tag and matching packaged Python sources and typing marker
bytes, and print archive sizes and SHA256. Use the same check in CI
and publish.yml. Existing build, license, installation and release
guards remain. Update the unreleased changelog for the existing
decoupled, temporal, physics and workflow features; no release date
or version change. Final CI for these archive checks is pending.
MacOS, CUDA, every dependency combination and external Trusted
Publishing configuration are not certified. Actual publication
requires a separate decision and external configuration.

## Phase 9: notebook usability and consistency

Phase 8 was merged in #2165; starting revision `b333ca3`.
Phases 1–8 remain complete within their original scope. The notebook
follow-up applies to the whole library, including real-data and benchmark
examples, rather than a temporal/physics-only cleanup.

- 9.1: inventory all manifest notebooks, API review signals and intentional
  factory/native paths; prioritize user-facing examples.
- 9.2: basic model, acquisition, optimizer and typed Study examples.
- 9.3: specialist models, AL/BO, mixed, constrained, transfer, preference,
  causal, contextual, temporal and physics workflows.
- 9.4: real-data, research and benchmark notebooks and shared helpers.
- 9.5: navigation, review decisions and execution evidence; retain explicit
  manual/slow distinctions and document unverified examples.

First changes: Notebook 02 uses direct categorical metadata for its first
candidate and a reusable domain without duplicate bounds for its loop;
Notebook 21 shares a domain between MixedPCA/PLS; Notebook 39 demonstrates
direct linear constraints and preserves the grouped joint constraint.
Notebook 46 already uses typed Study definitions; it is manual in the
manifest, so its execution needs separate evidence. Preserve factory
Notebook 62 and the native routes where teaching or actual workflow
semantics justify them. Do not add new public API or alter algorithms.

Extend the existing audit script with optional `--api-review` to inventory
literal/dynamic factory calls, native and dispatcher mixed calls, and
repeated bounds across examples and benchmarks. These are review candidates,
not automatic violations or runtime results; aliasing and indirect calls
can escape static inspection. The normal audit output is preserved.
Initial notebook edits require CI execution confirmation.

### Phase 9: ordinary optimizer paths

Initial revision `219eb31`: CI 50035057091, Notebook schema validation
50035057047 and Documentation links 50035057149 all succeeded.

Review native optimizer imports as well as factory usage. Prefer the public
robotorchan dispatcher in ordinary examples when its contract covers the
arguments; default BoTorch delegation preserves the original optimization
algorithm. Keep intentional native examples and unsupported upstream-specific
contracts. Do not replace native initializers or acquisition functions.

Updated notebooks 04, 05, 06, 32, 33, 34, 35, 36 and 37. Notebook 04
reuses a mixed domain instead of hand-written fixed-category loops; 06
uses direct categorical metadata. Notebook 35 imports the public optimizer
once rather than switching import paths in a later cell. The standard
acquisition notebook still uses native acquisition classes including qKG.
Notebook 03 has fixed fidelity bounds and two optimizer routes; review its
specialized fidelity contract separately rather than mechanically changing
imports. Extend API review inventory to distinguish native and robotorchan
optimizer imports. Search evidence is not an exhaustive inventory; all
remaining notebooks and new execution evidence remain to be reviewed.

### Phase 9: specialist model and classification optimizer paths

Revision `023ac77`: CI 50037586860, Notebook schema validation
50037586672 and Documentation links 50037586850 succeeded.

Reviewed and updated 07 (SAAS), 08 (MAP-SAAS/additive), 13 (robust),
16 (uncertain input), 17 (nonstationary), 18 (reduced), 19 (neural
reduction), 20 (reduced multitask), 22 (expressive), 24 (preference),
26 (binary AL), and 27 (binary extensions). All ordinary acquisition
optimization uses the public dispatcher with its default BoTorch backend.
Use shared mixed domains in 07/08/22 and direct categorical metadata
for individual mixed calls. For 13, a task column previously had equal
lower/upper bounds; use its valid task range and explicitly fix task
0 instead, retaining exactly the feasible fixed-task domain. Assert the
returned task coordinate. Do not treat task IDs as design categories.
Mixed q>1 BoTorch enumeration selects sequentially, not joint q search;
Notebook 27 explains this distinction.

Reviewed 30/31: retain native optimize_acqf_discrete for genuine finite
candidate pools, rather than replace with sampled continuous search.
Existing Sobol strategies are valid. Notebook 27 is manual in the
manifest and needs targeted execution evidence; 07/22 have specialist
CI. New head execution remains pending. The overall inventory, fidelity
and other specialist workflows, temporal/physics and application/benchmark
review remain open. No runtime API changes.

### Phase 9: fidelity, transfer, safe and decoupled workflows

Revision `b5247a3`: CI 50041519775, Notebook schema validation
50041519588 and Documentation links 50041519571 succeeded.

Updated 03/49 to use the public optimizer consistently. Use nondegenerate
fidelity bounds and fixed_features for the target-fidelity incumbent;
the actual MFKG observation remains free to select fidelity. In 03,
replace the manual category loop for mixed MF with categorical_values
plus a fixed fidelity. Preserve native BoTorch MFKG and cost utility.

Updated 43/51 to use public optimizer exports; preserve the safe workflow,
candidate-space and constraint semantics. In 52, TAF/RGPE accept direct
categorical_values and derive both model categorical columns and fixed
assignments. Assert batch shape and legal category values; explain the
mixed BoTorch enumeration's sequential candidate generation even for
a joint acquisition. Retain the specialized preference-pair optimizer
in 25 because the two points are optimized as a pair; its API requires
explicit cat_dims and fixed_features_list. Retain the dedicated
safe, combinatorial, contextual and decoupled workflows where needed.

Updated 66/67 to instantiate known local acquisitions and native
MFHVKG directly, retaining optimize_acqf_decoupled and its required
bounds/masks. No forced generic optimizer or new runtime APIs.

CI now generates the existing audit script's optional API-review
inventory CSV covering example and benchmark notebooks. A PR-only
matrix runs selected changed manual notebooks (27, 46, 49, 51, 52)
in independent jobs, using the existing runner; untouched manual
notebooks and main pushes do not acquire extra execution jobs.
This targets the gap between schema validation and actual execution.
Final execution, inventory and remaining notebook review are pending.

### Phase 9: temporal and physics workflow review

Revision `6c4ef4f`: CI 50044554286, Notebook schema validation
50044554204, and Documentation links 50044554236 succeeded.
Changed-manual jobs for 27, 49, 51 and 52 succeeded individually.
The API inventory job reported 139 notebooks, zero notebooks with invalid
Python code cells, 71 literal and 64 dynamic factory call sites,
19 native and 50 robotorchan optimizer import occurrences, four native
mixed call sites, eight direct mixed calls, nine reusable space calls,
and zero bounds-with-variable-space occurrences in the ordinary dispatcher.
Artifact 17108994334 contains the CSV; counts were verified in job
154275187295 logs, not the ZIP contents.

Reviewed temporal notebooks 70–91 and physics notebooks 92–100.
Updated 70–78, 80, 82, 83, 85, 87–89, 93, 95, 97–99:
21 notebooks. Keep same-category joint batches in 70/73; replacing
those loops by BoTorch mixed sequential enumeration would change the
feasible batch set and optimization semantics. Assert shared category
and fixed time/state where appropriate. For 75–78 use direct category
metadata and explicit fixed time when relevant; 78 replaces degenerate
time bounds with valid ranges and retains exact time via fixed_features.
80 uses the public Sobol dispatcher with shared variable space; do not
duplicate its bounds. Time-specific helpers keep their required bounds
and separate fixed-context/time contracts. Preserve the deliberate
factory comparison in 91 and specialist workflow methods in 79,
81, 84, 86, 90 and physics notebooks without applicable ordinary
optimizer calls. In 93 use direct PiBO/ColaBO builders, 95 directly
use the optimizer with native FixedFeatureAcquisitionFunction,
97–99 use public dispatcher. No model or algorithm changes.

Remaining: audit real-data/benchmark notebooks and shared helpers,
remaining basic/specialist paths and factory call sites, and obtain
new-head CI evidence. The static inventory is not an exhaustive
semantic review. Total changed notebooks so far: 52.

### Phase 9: real-data and benchmark notebook review

Revision `7df1c6b`: CI 50047673467, Notebook schema validation
50047673413 and Documentation links 50047673509 succeeded.
All four default notebook shards succeeded. API inventory in job
154288881665: 139 notebooks, zero invalid Python-code notebooks,
68 literal and 64 dynamic factory call sites, three native and 63
robotorchan optimizer import occurrences, zero native mixed calls,
12 direct mixed calls and 10 reusable-domain calls; zero duplicate
bounds in ordinary dispatcher calls.

Reviewed all 37 real-data case-study notebooks (including the 13
network-dependent temporal examples), the dielectric ceramic research
workflow and the eight benchmark notebooks listed in their respective
README files. Updated 11 case studies, the research workflow, and two
benchmark notebooks (14 additional notebooks; cumulative 66).
Use direct known model and acquisition constructors, retaining
FiniteReplay, eligible candidate IDs, score ranking, seed/budget,
measurement masks and stored benchmark results. Do not replace finite
catalog searches with continuous optimization. The concrete strength
case deliberately compares factory and direct constructors; keep it.
Benchmark unified_study deliberately compares factory and Study
workflows; keep the comparison while simplifying its mixed integer
domain via typed SearchSpace. Causal benchmark uses the public
dispatcher import and correctly describes Sobol as the backend.
Reviewed shared replay, partial_measurements, slump, engineering and
label_data helpers for optimizer/factory migration; no changes needed.
No saved results or runtime algorithms modified.

Target changed manual causal notebook for execution through existing
PR-only matrix, with the causal extra. API inventory also logs paths
for remaining literal factory and native optimizer imports to support
final review. Network-dependent temporal case study runtime verification
remains separate from static inspection. Pending final review of
remaining numbered and factory-oriented notebooks and new-head CI.

### Phase 9: lint recovery and remaining standard examples

Revision `a7c357f`: CI 50051847303 failed in test (3.11) job
154300185288 at Ruff lint: six I001 import-order findings and one
E501 (103 characters). Schema validation 50051847278 and documentation
links 50051847316 succeeded; Python 3.12/3.13 test jobs, all three
case-study shards and the specialist jobs listed in the first page
succeeded. Corrected all six notebook imports using the logged Ruff
diffs; split the long dielectric research import. No test expectations
or lint settings changed.

Reviewed remaining numbered examples 09–12, 14–15, 23, 28–29,
35, 40, 44, 46–48, 53, 58, 60–63, 65 and 68.
Use public optimizer imports in 40, 46, 58, 65; retain native BoTorch
acquisitions and explicit Sobol/specialized search semantics. In 35,
construct qGaussianParameterInformationGain directly. Notebook 46
already uses typed integer/categorical Study domains and now qualifies
for targeted manual execution. Keep factory demonstrations in 62,
63, 91, the concrete strength case and unified_study benchmark;
method-name-driven comparisons and recommendation builders are intentional.
The two finite-pool discrete optimizer imports in 30/31 are intentional.
Updated notebook count: 70 unique files (35 previously counted).
Final new-head lint, format, runtime and inventory evidence pending.
