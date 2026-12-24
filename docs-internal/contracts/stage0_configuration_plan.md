# Stage 0 — Factory, Registry and Configuration

## Phase 1 audit (2026-12-21)

Baseline: main at 2f9ad2afbc3653f909475cb6ee40f516c52f6311.

This is a static architecture audit, not a runtime certification. The recursive tree was not truncated. Major source files and the previous unified factory contract were inspected.

| Area | Evidence (under src/robotorchan unless specified) | Finding |
|---|---|---|
| Model creation | models/__init__.py, models/factory.py | String and Callable resolution already exist; reuse exact public names and builder aliases. |
| Model capabilities | models/registry.py, models/capabilities.py | Existing typed capability and documentation metadata; do not duplicate. |
| Acquisition | acquisition/factory.py, registry.py, capabilities.py | Existing constructors, builders and capability records. |
| Optimizers | optim/factory.py | Existing configured Callables, specialist and temporal entries. |
| Search strategies | optim/search_factory.py | File and contract tests exist; detailed configuration coverage not yet verified. |
| Workflow | workflow/problem.py, components.py | ProblemSpec and component selection already exist; preserve their semantics. |
| Study | study/study.py, generation.py | Existing lifecycle and candidate generation; verify persistence and configuration support separately. |
| Benchmark configuration | benchmarks/config.py, storage.py | Existing specialized files; assess reusable contracts before introducing general configuration. |
| Dependencies | pyproject.toml | Keep core independent of server/LLM SDKs. |
| Historical contract | docs-internal/contracts/unified_factory_design.md | Preserve positional-only identifiers, class/Callable identity, explicit failures, no implicit fit/fallback or dropped arguments. |

No dedicated general-purpose schema/serialization package was identified in the inspected paths. This does not prove absence of individual helpers. Kernel/mean/likelihood/prior/transform coverage, complete public inventory and persistence behavior require additional targeted inspection in implementation phases.

## Development plan

Goal: make supported scientific workflows discoverable, constructible and reproducible via validated data-only configuration while preserving native Python use.

### Proposed contract

- Existing create/get/list APIs remain the primary constructor resolution mechanism.
- A configuration descriptor has a stable component category, canonical existing identifier and typed parameters; nested component references are explicit and contextual.
- Separate runtime data (tensors, fitted models, callbacks) from portable configuration. Do not silently convert or serialize arbitrary Python objects.
- Expose constructor metadata, argument schema, defaults, required runtime references, capabilities, limitations and portability status. Derive from existing registries and signatures where reliable; use explicit schemas for ambiguous or complex arguments.
- Validate unknown names, extra keys, required inputs, types and nested categories; distinguish static compatibility, conditional requirements and runtime validation.
- Remote-safe resolution must be allowlisted: no arbitrary imports, eval, executable expressions, pickle or untrusted callable loading.
- Keep direct Python classes, custom Callables and native BoTorch objects usable without configuration. No wrapper solely to make a class configurable.
- Use versioned JSON-compatible contracts first. YAML is optional and only safe data loading is permitted. Configuration replay is not equivalent to fitted model checkpoint restoration.
- Keep FastAPI, MCP, authentication, job orchestration and LLM dependencies outside the core package.

### Implementation phases

| Phase | Scope | Gate |
|---|---|---|
| 2 | Canonical identifiers and discovery metadata | Mechanically compare public exports and existing registry entries; classify every scoped entry, preserve aliases, prevent duplicates. |
| 3 | Configuration contracts and validation | Versioned JSON-compatible descriptors, runtime references, deterministic errors, safe resolution; test malformed and unknown inputs. |
| 4 | Model and nested components | GP regression/classification plus representative advanced models, kernel composition, mean, likelihood, prior and transforms; native vs config construction parity. |
| 5 | Acquisition and optimization | Acquisition, sampler/objective/constraint, optimizer and search strategy configuration; mixed, batch, constrained, specialist routes tested. |
| 6 | Broader scientific workflows | BED, AL, UQ, physics, causal, temporal and calibration entry points classified by actual portability; no forced factory for arbitrary procedures. |
| 7 | Compatibility and workflow | Reuse ProblemSpec, selector, recommendation and Study; validate explicit selections and representative ask/tell loops. |
| 8 | Reproducibility | JSON round trips, schema version, data references, seeds, dependency provenance; distinguish configuration, trial history and model state. Verify existing storage before extending. |
| 9 | External consumer proof | Pure Python consumer using serialized requests and schema discovery; small optional FastAPI/MCP proof only outside core dependencies. |
| 10 | Final verification and documentation | Coverage matrix, negative and parity tests, representative end-to-end notebooks, implementation guide/API references, CI and final audit. |

Each phase should normally be one coherent PR. Test relevant existing contracts plus new behavior; do not create exhaustive Cartesian-product runtime tests. Mark entries supported, conditional, Python-only, dedicated route, unsupported or unverified with reason. Do not reclassify missing required support as out of scope merely to pass a gate.

### Acceptance

- Existing public signatures, canonical identifiers and direct class/Callable usage remain supported.
- All scoped entries have explicit discoverability and portability status.
- Supported configurations round-trip without silent parameter loss and construct the same native component type.
- Representative regression, classification, mixed/constrained BO, BED and Study workflows execute; advanced routes are documented and tested according to their contracts.
- Invalid configurations fail explicitly; untrusted input cannot resolve arbitrary Python code.
- No mandatory server/LLM dependency is added.
- Documentation clearly distinguishes portable config, live runtime objects and fitted state.

## Phase 1 limitations

No runtime tests were executed during this audit; full per-component constructor coverage, existing storage semantics, and current CI are not certified. This PR changes documentation only. The proposed schema shape and module placement remain design decisions to validate in Phase 2/3, not promises of existing API.

## Phase 2 — discovery contract

Use `robotorchan.discovery.list_components(kind)` and
`describe_component(kind, name)` for existing model, acquisition, optimizer,
search strategy and model proposal factory names. Legacy identifiers remain
accepted. Builder metadata and classification IDs are sourced from their
existing registries; dispatch and dedicated optimizer routes stay distinct.

Discovery reports original signature parameter kinds, requiredness, annotations
and literal versus opaque defaults. It does not execute the component or
promise JSON configuration compatibility. All configuration statuses remain
unverified until the relevant implementation phases. Import errors and
uninspectable signatures are explicit; optional dependencies are not installed
by discovery. Unknown names fail rather than triggering arbitrary imports.

The inventory is scoped to existing factory-supported names. Nested component
families and other scientific procedure entry points are assessed in Phases
4–6, not falsely marked portable in this phase.

## Phase 3 — portable configuration foundation

Public module: `robotorchan.configuration`. The version-1 descriptor contains
exactly `version`, `kind`, `type` and `params`. Runtime references use an
explicit object with a single `$ref` key, resolved only against a trusted
caller-supplied mapping. Nested component descriptors use the same versioned
format and must match the declared category.

```python
from robotorchan.configuration import build_component

config = {
    "version": 1,
    "kind": "model",
    "type": "SingleTaskGP",
    "params": {"train_X": {"$ref": "X"}, "train_Y": {"$ref": "Y"}},
}
model = build_component(config, references={"X": train_X, "Y": train_Y})
```

The initial explicit contracts cover SingleTaskGP and LogExpectedImprovement
as representative model and nested acquisition routes. Discovery continues
to list other factory names, but does not grant configuration support.
`list_configurable_components` reports the smaller verified contract scope;
`configuration_schema` exports JSON Schema for that scope and
`validate_config` returns a detached validated JSON-compatible descriptor.
No arbitrary module names, expressions, callables or pickle payloads are
accepted. No fitting or optimization runs implicitly. Runtime object type
checks and native constructor validation remain separate from wire validation.
The schema does not claim to validate tensor shapes, model compatibility,
or resource limits for deployment. Server-side authorization and limits
belong in the future service layer. Later phases expand contracts rather than
accepting arbitrary constructor keywords inferred from annotations.

## Phase 4 — model and nested component contracts

The initial model expansion covers eight classes: single-task, mixed,
multitask, multi-fidelity, variational, binary, multiclass and ordinal GP.
The supported parameter subset is explicit; omitted arguments preserve native
defaults, and explicit null is accepted only for declared nullable fields.
Advanced models, callable kernel factories, arbitrary physical functions,
variational strategy classes and fitted state remain outside the portable
subset; direct Python APIs remain available.

Native GPyTorch kernels (RBF, Matern, Periodic, Scale, Additive, Product),
means (Constant, Zero, Linear), likelihoods (Gaussian, Bernoulli), priors
(Normal, Gamma, LogNormal), and BoTorch Normalize and Standardize transforms
are resolved from fixed namespaces after allowlist validation. Kernel
composition supports recursive descriptors and component arrays; recursive
JSON Schema definitions replace the earlier inline-only schema. Trusted
runtime references are checked against the expected component category.
Constructor-specific numerical restrictions remain native validation.

Coverage is intentionally bounded: this is not a claim that every discovered
model or every constructor argument is portable. Additional model families
and parameter contracts need explicit validation and parity evidence.

## Phase 5 — acquisition and optimization contracts

Extend the portable subset with analytic and scalar Monte Carlo acquisition
functions, normal MC samplers, identity and linear MC objectives, all eleven
scalar dispatcher identifiers, three original-space search strategies, mixed
variable spaces, and linear candidate constraints. Optimizer descriptors
return the existing configured callable; construction does not execute search.
The caller may supply the acquisition at invocation or bind it in the descriptor.

Integer dimension maps use canonical decimal string keys on the wire and
integer keys at runtime. Candidate linear constraints preserve native
indices/coefficient tensors and rhs, including inter-point tuples, through
trusted runtime references. Inequality direction remains greater than or
equal to rhs; equality constraints retain equality semantics. Bounds, dtype,
device and constraint feasibility are checked by the existing native routes.
Output constraints are not candidate constraints.

Nonlinear callbacks, arbitrary objective functions, backend-specific option
dictionaries, specialist and vector optimizers, and multi-objective acquisitions
are not yet supported by these portable contracts. Existing native Python
APIs remain available. The configured callable retains its native call-time
override behavior and is not an external authorization boundary.

### Literal linear constraint arrays

A linear constraint may use either two runtime references or two direct JSON
arrays for indices and coefficients. Mixing a literal and a reference within
one triple is rejected. Direct indices support both intra-point integer
lists and inter-point lists of [batch_index, dimension_index] pairs.
Coefficients are finite numeric arrays of matching nonzero length. Literal
tensors are constructed on CPU with int64 indices and float64 coefficients,
independent of global PyTorch defaults. Existing optimizer backends handle
candidate-device/dtype alignment according to their native contracts; callers
requiring exact tensor placement can continue to use runtime references.

```python
constraints_config = {
    "version": 1,
    "kind": "constraint",
    "type": "CandidateConstraints",
    "params": {
        "inequality_constraints": [
            {"indices": [0, 1], "coefficients": [1.0, 1.0], "rhs": 0.5},
            {"indices": [0, 1, 2], "coefficients": [-1.0, -1.0, -1.0], "rhs": -1.0},
        ],
    },
}
constraints = build_component(constraints_config)
```

### Cross-phase usability review: literal tensors

All existing portable tensor-valued parameters now accept rectangular numeric
JSON arrays as well as runtime references: training data, observation variance,
bounds, inducing locations, baseline/pending points, objective weights and
initial conditions. Integer inducing-point counts remain supported. Literal
arrays use deterministic CPU float64, except classification targets (int64)
and linear constraint indices (int64). No implicit reshaping or broadcasting
is performed. Reference tensors retain their original dtype and device;
mixing incompatible literal and referenced tensors is subject to native
validation. For GPU or non-default precision, use runtime references.
Malformed, ragged, nonfinite and boolean arrays are rejected. JSON Schema
describes the recursive array structure, while Python validation enforces
rectangularity and finite numeric values.

Example: a self-contained regression configuration requires no references.

```python
model = build_component(
    {
        "version": 1,
        "kind": "model",
        "type": "SingleTaskGP",
        "params": {
            "train_X": [[0.0], [0.5], [1.0]],
            "train_Y": [[0.0], [0.25], [1.0]],
        },
    }
)
```

Native Python constructors remain the preferred route for already available
Python objects when no portable configuration is needed. References remain
useful for large datasets, fitted models and service-owned objects.

## Phase 6 — scientific entry points and portability boundaries

The scientific subset adds regression and classification active learning,
Gaussian and likelihood-based Bayesian experimental design, functional variance
reduction, native probability distributions, UQ and sensitivity procedures,
physical means and kernels, causal graphs and interventions, temporal kernels,
autoregressive feature generation and calibration procedures.

The analysis category returns a configured native callable (functools.partial);
calling it explicitly runs the analysis and returns the original result type.
It does not implicitly fit or evaluate a model during configuration build.
Native procedures can still be called directly. Known constructors and
analysis entry points resolve from fixed source modules, never from user
supplied import strings.

For example, configure a Morris analysis with a trusted Python response:

```python
run = build_component(
    {
        "version": 1,
        "kind": "analysis",
        "type": "morris_indices",
        "params": {
            "model": {"$ref": "response"},
            "bounds": [[0.0, 0.0], [1.0, 1.0]],
            "n_trajectories": 16,
            "seed": 42,
        },
    },
    references={"response": response},
)
result = run()
```

Physical equations, arbitrary likelihood and sampling functions, and custom
response callables are trusted runtime references, not serialized executable
code. CausalGraph accepts explicit parent mappings; HardIntervention accepts
named numeric values. Neither infers a graph or performs causal optimization.
Temporal kernel construction preserves native parameter validation. Scientific
analysis, calibration and time-series functions retain their existing numerical
and data-availability contracts.

The phase provides representative routes, not exhaustive scientific coverage.
Advanced BED estimators, SCM equations and causal optimization, online temporal
state, full calibration, and remaining UQ methods need further explicit
contracts or remain Python-only. No arbitrary callable loading is allowed.

## Phase 7 — native workflow and scalar Study integration

ProblemSpec descriptors preserve native purpose and capability validation.
check_workflow_config delegates to check_compatibility and returns its
original decision including reasons and conditions. A Study descriptor
constructs the existing Study, not a second experiment manager.

The initial scalar regression route accepts named continuous bounds, typed
integer and categorical variables, explicit model/acquisition/optimizer
selections and optional candidate constraints. Study owns training data,
thresholds, pending points, bounds and batch size; component selections
therefore use a short type/params object with those fields excluded. The
existing CandidateGenerator supplies them from trial history. Incompatible
or unknown static selections are rejected, conditional selections retain
native runtime validation. No implicit optimization happens on construction.

```python
config = {
    "version": 1,
    "kind": "study",
    "type": "Study",
    "params": {
        "search_space": {
            "version": 1,
            "kind": "search_space",
            "type": "SearchSpace",
            "params": {"bounds": {"x": [0.0, 1.0]}},
        },
        "model": {"type": "SingleTaskGP"},
        "acquisition": {"type": "qLogExpectedImprovement"},
        "optimizer": {"type": "sobol", "params": {"raw_samples": 128}},
        "seed": 42,
    },
}
study = build_component(config)
trial = study.ask()
study.tell(trial, trial.params["x"])
```

This subset is explicitly scalar regression. Classification active learning,
multi-objective, temporal and decoupled Study paths are not claimed portable
through this route. Existing dedicated APIs remain available. Storage and
replay are separate Phase 8 work.

## Phase 8 — reproducibility and observation replay

Existing benchmark storage, trajectory persistence and checkpoint formats
remain independent: they include benchmark-specific tensor schemas, budgets
and generator checkpoints. Study uses the existing native Trial and
create_study(initial_trials=...) contracts instead. The new reproducibility
module stores validated descriptors and untimed scalar trial histories as
non-executable JSON. Configuration hashes preserve insertion order because
named search-space dimension order is scientifically meaningful.

The artifact records its schema version, configuration and SHA-256,
required runtime reference names, optional caller-provided reference
versions, Python/platform/dependency versions and trial snapshots. Loading
does not resolve external objects or fit models. Restore uses the native
Study constructor and historical trial snapshots. It is observation replay,
not a bitwise continuation checkpoint: the configured seed is retained
but RNG progress, fitted state, optimizer state and historical joint batch
membership are not restored. Reference versions are caller assertions, not
automatic content verification. The caller must supply the actual Study
descriptor and trusted references. Environment provenance is informational,
not an automatic dependency installer or compatibility guarantee.

```python
from robotorchan.reproducibility import restore_study, save_study_history

save_study_history("history.json", config, study)
restored = restore_study("history.json")
trial = restored.ask()
```

No pickle, arbitrary code loading, server SDK or new dependency is used.

## Phase 9 — external consumer proof

An external Python consumer uses the public catalog and JSON Schema, sends
JSON-roundtripped descriptors, constructs a model, explicitly fits it,
supplies a trusted fitted-model reference to an acquisition, and obtains
JSON-compatible candidate responses from a configured optimizer. A second
test exercises serialized Study ask/tell messages, history persistence and
resumption. The installed-wheel smoke test also constructs a model from
JSON rather than relying solely on an editable checkout.

```python
from robotorchan.configuration import (
    configuration_schema,
    list_configurable_components,
    list_configuration_kinds,
)

catalog = {kind: list_configurable_components(kind) for kind in list_configuration_kinds()}
schema = configuration_schema("model", "SingleTaskGP")
```

Discovery now distinguishes exact supported configuration IDs, aliases with
a supported canonical ID (use that canonical ID), and unverified entries.
Support means an explicit parameter contract exists, not that every native
argument is portable or every scientific combination is valid.

The proof uses no web framework. FastAPI and MCP may consume these public
contracts in a separate service package; authentication, authorization,
reference ownership, input/resource limits, concurrent job execution,
transport error mapping and durable server storage are not implemented here.
The host controls trusted references; never accept arbitrary callable or
object registries from a remote client. Numerical arrays are converted to
JSON by the consumer, not by replacing native result objects.

## Phase 10 — final audit and remaining coverage

The final audit adds a schema export gate for every declared contract and a
factory inventory consistency gate for model, acquisition, optimizer and search
strategy. FunctionalVarianceReduction is explicitly discoverable because its
native implementation is owned by UQ rather than the acquisition factory.
Basic qKG and qLogNEHVI descriptors close prominent acquisition gaps; the
latter has a representative candidate-generation test. Neither establishes
coverage for all one-shot, constrained or multi-objective configurations.

| Area | Evidence / remaining boundary |
| --- | --- |
| Regression, classification | Existing configuration parity tests; advanced model families remain unverified |
| Mixed and linear constraints | Existing literal/reference optimizer parity tests |
| Multi-objective | Basic qLogNEHVI candidate test; partitioning and output-constraint contracts remain |
| Lookahead | Basic qKG descriptor; execution evidence still required |
| BED, UQ, physics, causal, temporal | Representative scientific tests; specialized workflows remain native |
| Study and replay | Scalar ask/tell and history tests; exact RNG/model-state checkpoint remains absent |
| External consumer | Existing JSON consumer and installed-wheel smoke tests; server transport is Stage 1 |

The configuration catalog is not exhaustive and unverified entries are not
silently promoted to supported. Completion requires successful CI, including
notebook execution, and review of remaining unsupported parameters and routes.

### Follow-up coverage expansion

Add MixedMultiTaskGP, MixedSingleTaskMultiFidelityGP, MapSaasMultiFidelityGP
and AdditiveMapSaasMultiFidelityGP contracts. Mixed kernel factories may
use trusted callable references. Add qLogEHVI with a native nested
FastNondominatedPartitioning descriptor, and scalar dispatcher options and
optimizer_options with JSON scalar/nested-map values. Backend validation
remains native; arbitrary callback loading and server resource authorization
remain excluded. These contracts are not evidence of exhaustive execution.

### Additional model and posterior coverage

Add explicit contracts for four tree/ensemble regression models, five
linear dimension-reduction GP variants, four single-task MAP-SAAS variants,
PairwiseGP and analytic expected utility, and ScalarizedPosteriorTransform.
Native defaults and direct constructors remain authoritative. Tree models
require their existing optional dependencies; arbitrary estimator kwargs
are not automatically exposed. Scalarization is available for scalar
analytic and MC acquisitions that accept a posterior transform. The Study
selection catalog remains scalar-regression-specific. Constructor tests
cover PCA, preference and scalarization; further numerical execution
evidence remains required.

### Robust, nonstationary and deep GP expansion

Add explicit contracts for five nonstationary GP variants, four Student-t
observation GP variants, four deep GP variants, relevance pursuit and
heteroskedastic single-task models. These preserve their native training
and inference contracts; construction does not establish standard BO
compatibility for non-Gaussian or specialist posteriors.

Nonlinear candidate inequalities and equalities accept arrays of objects
with a trusted callable reference named function and a boolean is_intrapoint.
Native CandidateConstraints performs equality tolerance expansion and
backend validation. This is not an expression parser and does not accept
executable text. Output constraints remain a separate contract.

### Output constraints and temporal/uncertain model expansion

Add uncertain-input and uncertain-categorical models, four joint neural
encoder variants, spectral mixture GP, state-space Matern GP and the
canonical DynamicGP and TemporalSKI builder identifiers. Native constructor
semantics apply, including the decision-time availability filter. Missing
observations represented by NaN require trusted runtime tensors rather than
nonfinite JSON arrays.

Six MC improvement acquisitions accept output constraints as an array of
trusted callable references. Their native sample feasibility convention is
constraint(samples) <= 0, distinct from candidate-space inequalities >= 0.
No expression evaluation is introduced. Tests cover a scalar constrained
acquisition evaluation and representative uncertain-input and state-space
construction. Other variants require their own numerical evidence.

### Dedicated optimization and scientific analysis

Add TuRBOStrategy and TuRBOState, fixed-time acquisition optimization and
dynamic Thompson proposals using the native factory routes. Scalar Study
keeps its original dispatcher-only optimizer scope. Initial TuRBO infinite
best-value sentinels are represented by omitted fields, not JSON Infinity.
Add quadrature propagation, polynomial chaos, Shapley sensitivity,
Gaussian mixture information gain, ensemble assimilation, and deterministic
structural causal model construction. Structural equations are named trusted
callable references. These routes preserve native result types and require
explicit invocation for analysis and proposals. Full TuRBO-m state replay,
specialist optimizers and other scientific variants remain separate gaps.

### Specialist optimizer and coverage inventory

Add initial multi-region TuRBO state construction, contextual optimizer,
decoupled optimizer with boolean evaluation masks and a cost budget,
continuous and mixed NSGA-II, and posterior-safe acquisition optimization
with typed continuous outcome constraints. Budget configuration does not
restore pending reservations. Safe selection is not a physical guarantee;
custom vector objectives and cost functions require trusted callable
references. Full multi-region history and model state remain separate.

The public discovery.configuration_coverage(kind) reports direct contract
IDs, alias-only IDs, base-class-only IDs, unverified IDs, unresolved optional
imports and configuration-only IDs. Its denominator counts accepted identifiers, not
unique algorithms or complete argument coverage. It is a discovery audit,
not a numerical validation claim.

### Classification, transfer and discrete search

Add twelve tree classifier contracts (binary, multiclass and ordinal), three
deep GP classifier contracts, RGPE model construction and deferred weight
and warm-start selection analyses, plus discrete trust-region state and
two Hamming search strategies. Tree classifiers retain probability-only
semantics; ordinal tree classifiers do not implement an ordinal likelihood.
The estimator arguments are an explicit subset rather than unrestricted
keyword forwarding. Transfer functions preserve source/target model roles.
Discrete state remains caller-managed. Excluded-point histories and richer
transfer datasets are not yet portable through these contracts.

### Multifidelity, lookahead and classification acquisitions

Add native multifidelity KG with nested affine fidelity cost and inverse
cost utility contracts, multistep lookahead with nested samplers, latent
and regression straddle variants, joint posterior entropy, temporal
classification acquisitions, and dynamic acquisition builders. Projection
and expansion are trusted callable references; no arbitrary expression
evaluation is introduced. One-shot optimization continues to require
augmented initial conditions or the corresponding native initializer.
Representative tests cover multifidelity KG construction and multistep
evaluation. Full numerical validation of every added combination remains
separate from contract availability.

### Quantitative signature audit

Add public configuration_parameter_audit and a CI-generated JSON report
covering all five factory categories. The report distinguishes matched
parameters, native-only parameters, required native inputs missing from
a descriptor, deferred runtime inputs and variadic keyword candidates.
Print coverage counts and explicit review items in CI, upload the complete
report rather than committing a stale snapshot. Static signature matches
are not a substitute for construction and numerical execution evidence.

### First measured coverage and search strategy completion

CI run 50928898476 reported direct coverage of 68/395 model identifiers,
40/124 acquisitions, 17/36 optimizers, 6/14 strategies and 1/2 proposals.
Overall direct coverage was 132/571; 22 more identifiers were alias-only.
No REVIEW lines were printed for explicit configuration-only parameters
or missing required native parameters. This is static evidence only.

Add the remaining eight search strategies: ALEBO, HeSBO, REMBO, BAxUS,
BAxUS Thompson sampling, mixed-space, tree ensemble and latent-space.
Add BAxUS initial state and literal fixed-feature assignment arrays.
A fitted latent reconstruction remains an explicitly typed trusted
reference; configuration does not fit a reducer. Preserve native
constraint limitations and distinguish initial state from full replay.
Enforce exact search-strategy registry coverage in the regression suite.

### Complete optimizer and model proposal registry coverage

CI run 50936780297 confirmed all 14 search strategies are configurable.
Add the remaining 19 optimizer identifiers (direct backend APIs, mixed
one-shot and temporal specialists), and the remaining dynamic multi-region
proposal plus its initial state. Dedicated backend functions remain
deferred native callables, with execution-time arguments allowed.
The dynamic state descriptor initializes counters; pending and completed
reservations are not restored. Scenario-dependent cost objects and custom
optimizer implementations require further explicit contracts; full
argument coverage is not claimed. Exact optimizer and proposal inventory
tests prevent silent omission of registered names.

### Robust and observation-noise model families

CI run 50938980411 confirmed 36/36 optimizer, 14/14 search strategy and
2/2 model proposal identifiers directly configurable. Extend model
coverage with 16 explicitly named robust and noise-aware GP contracts:
relevance pursuit, heteroskedastic, contaminated likelihood, joint
heteroskedastic and replicate-noise variants. Share arguments within
families while preserving the distinct multitask, mixed and fidelity
signatures. Replicate counts use integer tensors; raw replicate data
and observed variance remain explicit inputs. No implicit estimation
or fitting is performed by configuration.

CI run 50942244018 identified two non-public prototype classes in the
heteroskedastic Kronecker family. They are not exported by the model facade
or registered by the factory. Remove their configuration entries rather
than silently promoting prototypes to public APIs. Their publication and
configuration require a separate model capability review. Retain the 16
public model contracts and strict inventory regression tests.

### Reduced and neural latent model families

CI run 50945332865 verified 84/395 direct model identifiers after the
prototype correction. Add 34 explicitly registered and publicly exported
model contracts covering mixed PCA/PLS/random projection, long-format
and Kronecker multitask reduction, pretrained autoencoders and VAEs
(including supervised variants), and joint encoder/autoencoder/VAE
families. Share explicit constructor argument groups, preserving the
different mixed, Kronecker and long-format task semantics. Native
constructors may fit reducers during initialization; configuration adds
no separate fitting step. Custom reducer and feature-extractor objects
remain outside this batch. Representative PCA construction tests and
registry checks supplement the static contracts; full numerical and
inherited keyword argument verification remain open.

### Fully Bayesian, sparse and multifidelity classification models

CI run 50955097844 confirmed 118/395 direct model identifiers.
Add 19 public model contracts: four fully Bayesian SAAS variants,
ALEBO, six sparse SAAS/MAP-SAAS classifiers, six multifidelity classifiers,
and two latent Kronecker variants. Keep MCMC fitting outside descriptor
construction and distinguish sparse classifier priors from fully Bayesian
regression. Preserve fidelity, categorical and task-specific arguments.
Specialized Pyro models and custom variational strategy/allocator objects
remain outside this batch. Binary and multiclass construction tests and
a fully Bayesian schema test complement registry checks; MCMC execution
and all numerical combinations are not verified by these tests.

### Temporal state-space and streaming models

CI run 50965780443 confirmed 137/395 direct model identifiers, plus
32 alias-only identifiers. Add nine existing special-model contracts:
censored observations, scalar and multi-output colored noise, multi-output
Matern state space, temporal binary graph, GP state space, long-format
multi-output, scenario moment and streaming variational GP. Preserve
native initial-state and observation semantics. JSON arrays remain finite;
NaN observations and one-sided infinite censoring bounds require trusted
runtime tensor references. Streaming initialization explicitly requires
an evaluated compatible variational GP reference; no implicit fit or
eval is performed. Representative construction tests cover finite
censored observations and multi-output state space.

### Structured models and physical kernels

CI run 50971104438 confirmed the preceding 14 structured-model contracts.
Add four more public models (SACGP, LCEAGP, HeterogeneousMTGP and its
mixed variant), and six physical kernel contracts (modulated residual,
physical covariance, anisotropic, Green function, curl-free and
divergence-free). Physical kernels remain native composable components
rather than new model wrappers. Callable physical laws must be provided
as trusted runtime references. Heterogeneous training datasets use
lists of independently validated tensor literals or references, and
feature index lists remain explicit. Context decompositions use named
index lists. Hierarchical branch keys are converted to numeric keys
with duplicate numeric levels rejected. Regression checks cover
hierarchy validation, heterogeneous descriptors, BOCS construction and
a physical anisotropic kernel reference. Full fitting and posterior
parity for every new combination remains unverified.

### Robust classification and probabilistic boosting

CI run 50975830290 confirmed 164/395 direct model identifiers, with
32 alias-only identifiers. Add 12 public model contracts: seven binary
robust classification variants (contamination, asymmetric/input-dependent
label noise, nonstationarity and replicate labels), four multiclass or
ordinal robust classification variants, and NGBoostSurrogate.
Noise-rate functions use trusted callable references, and transition
matrices and contaminant distributions use native tensor arguments.
NGBoost configuration covers common explicit scalar hyperparameters,
not arbitrary estimator constructors or arbitrary keyword forwarding.
Uncertain-input classifiers and remaining reduced classification families
require separate contracts. Construction checks cover label-noise binary,
contaminated binary and ordinal classifiers; optional NGBoost execution
and full fitting parity remain unverified.

### Reduced, uncertain-input and multitask classification

CI run 50984514552 passed the preceding robust classification contracts.
Add 28 publicly exported model contracts: nine linear dimensionality
reduction classifiers, one joint encoder, six uncertain-input classifiers,
three mixed single-task classifiers, six multitask classifiers (including
block-design Kronecker variants), and three ALEBO classifiers.
Candidate-input uncertainty is a prediction-time operation, not an
implicit uncertainty distribution over training inputs. Keep candidate
uncertainty parameters outside constructor descriptors. Preserve
categorical indices, task features and class counts. Custom feature
extractors and variational components remain outside these contracts.
Representative construction checks cover reduced, mixed, uncertain-input
and multitask ordinal classifiers. Full fitting and posterior parity
remain unverified.

### Expressive kernel model families

CI run 50993874428 passed the preceding classifier contracts.
Add 23 public model contracts across Infinite Width BNN and Spectral
Mixture regression and classification, including mixed, multitask and
Kronecker regression variants. Preserve constructor-specific arguments;
in particular, do not expose inducing-point controls for multiclass BNN
constructors that do not accept them. Spectral initialization follows
the native constructor; no fitting is triggered by configuration.
Representative construction tests cover five regression and binary
classification routes. Custom variational components and full fitting
parity remain unverified.


### Predictive information gain acquisitions

Add four public EPIG acquisition contracts, including joint and
conditional variants. Preserve target tensor literals and typed
references, scalar or tensor observation noise, and optional target
weights. Joint noise functions require trusted callable references;
conditional pending points remain explicit. Representative construction
and forward checks cover all four names with literal and referenced
target points. CI verification remains pending.


### Temporal cost and robust acquisition wrappers

Add portable contracts for temporal cost adjustment and continuous
and binary scenario aggregation. Nested acquisitions or typed
acquisition references retain their native implementations. Costs,
delays and optional risk aggregation use trusted callable references;
the default risk remains native worst-case aggregation. Scenario
offsets and boolean flip masks accept literals or typed tensor
references. Normalize dimension lists to native tuples. Tests compare
wrapper values against explicit scenario aggregation and cost scaling.
Categorical tensor maps and decoupled history contracts remain open;
CI verification is pending.


### Temporal Gaussian information contracts

Add seven direct contracts for the public temporal Gaussian information family:
- `TemporalIntegratedVarianceReduction`
- `TemporalInformationGain`
- `TemporalUncertainty`
- `TemporalLevelSetReduction`
- `TemporalConditionalVarianceReduction`
- `TemporalConditionalInformationGain`
- `TemporalConditionalLevelSetReduction`

Reference grids, weights and pending inputs accept numeric arrays or typed tensor
references. Observation variance is required; level-set thresholds are required
where applicable. Construction uses the native acquisition without fitting.
Parameterized regression tests exercise finite nonnegative forward values.
Coverage totals remain pending CI inventory verification.


### Temporal categorical and deadline-aware decoupled contracts

The categorical robust acquisition accepts dimension-keyed tensor literals or
per-dimension typed references. Four public deadline-aware decoupled acquisitions
accept typed native history, heterogeneous model, base acquisition and ListSampler
references where required. Arrival callbacks remain trusted Python references;
no callback source or nonfinite JSON history placeholders are accepted.
Observation variances permit null for categorical outputs. Native histories are
reference-only to retain their existing unresolved-observation semantics.
Categorical forward execution and invalid native references have regression tests;
positive decoupled execution through configuration remains a follow-up audit item.


### Deadline-aware positive execution audit

The four temporal decoupled contracts now have native-versus-configured forward
comparisons in existing temporal regression tests, covering both deadline cases
and heterogeneous q=1/2 cases. Heterogeneous information additionally exercises
literal grids, boolean masks, weights and nullable observation variances.
Native model fitting remains explicit in the existing test setup only.


### Bayesian experimental design and particle information contracts

Add seven direct acquisition contracts for variational information, goal-oriented
information, single- and two-stage EVSI, cost and robust wrappers, and particle
information. Explicit distributions, likelihood and sampling callbacks, utility
tables, particles and base samples retain native semantics. No proposal fitting
or arbitrary callback import is performed. Tests compare configured and native
forward values, including all three variational estimators and finite-posterior
literal/reference particle inputs. CI verification remains pending.


### Forecast and temporal hypervolume contracts

Add the public ForecastAwareAcquisition class and three registered builders:
ForecastLogEI, TemporalLogEHVI and ForecastLogEHVI. Context dimensions are
normalized to native tuples; forecast scenarios, reference grids and weights
retain literal and typed tensor reference support. Scenario acquisitions use
nested component descriptors or trusted references. Extend native factory
parity tests to configured forward execution for q=1 and q=2. Builder names
are canonical public names, not separate direct contracts for make_* aliases.
CI verification remains pending.


### Calibration, model discrimination and prior-guided builders

Add the five remaining canonical acquisition builders: CalibrationInformationGain,
ParticleCalibrationInformationGain, ModelDiscriminationInformationGain, PiBO and
ColaBO. Calibration objects, Gaussian parameter posteriors and prior modules use
strict native reference types; calibration sequences use typed reference arrays.
Parameter draws and bounds accept tensor literals or references. No calibration
or model fitting is introduced by configuration. ColaBO retains its native path
sampling and path-extremum optimization during construction. Regression tests
compare native and configured forward values; CI verification remains pending.


### Decoupled and classifier feasibility acquisitions

Add four native decoupled acquisition contracts and two classifier feasibility
acquisition contracts. Preserve typed model-list, heterogeneous model, sampler,
classifier probability and module references. Per-output optional noise callbacks
are represented by nullable trusted references; masks remain boolean tensors.
Regression tests cover classifier feasibility and three decoupled forward routes.
The heterogeneous component-array route still requires positive execution audit.
CI verification remains pending.


### Decoupled active learning execution and lint correction

Correct the three Ruff diagnostics from CI run 51250815872. Add configured
versus native heterogeneous active learning evaluation with four output-specific
components, a referenced boolean mask and literal output weights. Training in
this regression remains explicit and external to configuration.


### Temporal model builder extension

CI run 51252683258 measured 227/395 direct model identifiers and 81/124
acquisition identifiers (83 and 10 alias-only respectively). Optimizers,
search strategies and model proposals retained complete direct coverage.
Add six temporal model builders covering history-based decoupled and binary
graph models, scalar and multioutput SVGP, local and weighted GP. Preserve
caller-filtered history semantics, typed history references and explicit noise.
Representative posterior parity checks cover five builders; history-based
decoupled execution and remaining model builders remain audit items.


### Temporal variational regression correction

CI run 51256161485 exposed an exact-GP state-loading assumption in the
SVGP parity tests on Python 3.11, 3.12 and 3.13. Both constructors completed;
BoTorch state loading attempted to access absent train_targets. Compare
independently constructed native and configured posteriors with matched RNG
for lazy variational initialization, without copying parameters or changing
native model implementations. The mean and variance assertions remain.

### Native probability and posterior uncertainty acquisitions

CI run 51269998335 confirmed 81/124 direct acquisition identifiers and
10 alias-only identifiers. Add six native analytic and Monte Carlo
contracts for log and batch probability of improvement, analytic
and MC posterior standard deviation, and lower confidence bound.
Keep analytic versus MC signatures distinct, preserve scalar or tensor
improvement thresholds, and allow trusted callable residual constraints
for the MC variants that accept them. Construction and finite-forward
tests exercise each newly declared acquisition with its native class.
No implicit model fitting or optimization is introduced.

### Analytic outcome constraints and multi-objective acquisitions

CI run 51287391959 confirmed 87/124 direct acquisition identifiers and
10 alias-only identifiers. Add seven native acquisition contracts for
analytic constrained improvement and feasibility, EHVI/qEHVI/qNEHVI,
and qLogNParEGO. Analytic outcome bounds use JSON index keys and
two-element lower/upper arrays, with null for an absent side; convert
these to native integer-keyed tuples. Add three multi-output objectives
and expose them in existing log hypervolume acquisitions. The objective
category is distinct from scalar MC objectives. Regression checks cover
analytic constraints, invalid bounds and weighted objective construction.
Full numerical parity across all multi-objective combinations remains open.

### Entropy search and preference acquisitions

CI run 51294434835 confirmed 94/124 direct acquisition identifiers and
10 alias-only identifiers. Add twelve native contracts: MES/GIBBON and
their multifidelity variants, single- and multi-objective JES/PES,
multi-objective max-value entropy search, qEUBO, pairwise BALD, and
integrated negative posterior variance. Keep the native signatures
distinct; multifidelity GIBBON does not expose unsupported trace
expansion. Pareto samples, sampled optima and integration grids are
explicit caller inputs, not implicitly generated by configuration.
Nonfinite hypercell bounds require trusted tensor references.
Preference outcome models use typed deterministic-model references.
Representative finite-forward tests cover MES, GIBBON, integrated
variance and qEUBO; remaining combinations require execution checks.

### Analytic noisy improvement and hypervolume knowledge gradient

CI run 51300703356 confirmed 106/124 direct acquisition identifiers
and ten alias-only identifiers. Add five native contracts for analytic
NEI/LogNEI, batch log feasibility, and single- and multifidelity HVKG.
Analytic noisy improvement requires a compatible fixed-noise GP.
HVKG accepts explicit boolean evaluation masks, typed multi-output
objectives, fantasy samplers and target fidelities for the multifidelity
variant. Custom terminal value-function classes remain Python-only.
Representative tests cover analytic noisy improvement, log feasibility
and HVKG construction. The remaining acquisition identifiers must be
identified from the exact discovery inventory before adding contracts.

#### HVKG model compatibility correction

CI run 51309288736 exposed the native ModelList requirement for
hypervolume knowledge gradient. Both HVKG contracts now require a
typed ModelList reference, without silently splitting a multi-output GP
or changing the model's dependence structure. The regression test uses
two independent scalar GPs in a native ModelListGP and checks rejection
of an incompatible single GP.

### Contextual and hierarchical classifiers

Add six publicly exported binary, multiclass and ordinal classifier
contracts covering contextual and hierarchical task structure.
Preserve context, group and subgroup feature indices and optional
rank controls. Binary models retain their supported inducing point,
mean and input transform options; custom variational strategy and
allocator objects remain outside these portable contracts.
Representative construction tests cover four model variants.
This change is independent of the preceding UCI download retry fix;
combined CI results remain to be confirmed.

### Expressive classification and reduced multifidelity GP contracts

CI run 51339285996 confirmed 245/395 direct model identifiers and
101 alias-only identifiers; 49 remain unverified. The acquisition
audit confirmed 111 direct and ten alias-only identifiers and no
configuration-only or missing-required-parameter review warnings.
The previous update added six nonstationary and joint-encoder
multiclass/ordinal classifier contracts and removed the unsupported
posterior transform from the analytic NoisyExpectedImprovement
contract. Add representative construction tests for all six classifiers.

Add PCA, PLS and random-projection multifidelity GPs with explicit
design-reduction dimensions and fidelity features. Preserve the
native restriction against linear-truncated fidelity covariance in
these reduced models. Also add mixed pairwise preference GP and
mixed variational GP contracts. Pairwise likelihoods use trusted,
typed runtime references. Variational strategy classes and inducing
point allocators remain outside the portable contract.
Construction tests cover all five additions, including preservation
of fidelity indices and reduced design dimensions.

### Model composition and classification ensembles

CI run 51345399216 confirmed 250/395 direct model identifiers,
101 alias-only identifiers and 44 unverified identifiers. Add twelve
contracts for model lists, heterogeneous model composition, weighted
classification ensembles and bootstrap classification ensembles.
Nested child descriptors and trusted references preserve each member's
native model type and training semantics. Positional model/member
arguments are unpacked only for explicitly registered containers.
Optional heterogeneous model/output names accept strings or nulls.
Reference resolution for component arrays preserves the declared
runtime type, allowing nn.Module members where the native container
supports them. Arbitrary bootstrap estimator kwargs remain outside
the portable contract. Construction tests cover the three composition
containers and four explicit-member classification ensembles; fitting
and bootstrap execution parity remain to be verified.

### Final identifier classification and acquisition execution checks

CI run 51479666890 exposed two test assertions that still expected
only the previous discovery categories. The two sklearn classifier
base classes have no standalone portable estimator contract; their
concrete subclasses retain their own contracts. Keep both identifiers
in the factory inventory and explicitly count them as base-class-only.
Assert the categories are mutually exclusive and cover the complete
inventory, and verify that alias-only entries resolve to configured
canonical names.

Add JSON round-trip and native forward parity checks for
ScalarizedPosteriorMean, ProjectedAcquisitionFunction and
PairwiseMCPosteriorVariance. Projection and custom preference-link
behavior use trusted runtime references. These checks do not establish
complete native parameter portability or fitting parity.

### Final identifier inventory verification

CI run 51481712543 confirmed the following configuration inventory:

| Category | Direct | Alias-only | Base-class-only | Unverified | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Model | 279 | 114 | 2 | 0 | 395 |
| Acquisition | 114 | 10 | 0 | 0 | 124 |
| Optimizer | 36 | 0 | 0 | 0 | 36 |
| Search strategy | 14 | 0 | 0 | 0 | 14 |
| Model proposal | 2 | 0 | 0 | 0 | 2 |
| Total | 445 | 124 | 2 | 0 | 571 |

All 569 non-base-class identifiers have direct or canonical alias coverage.
No imports were unavailable in this CI environment. Python 3.11 reported
6314 passed and 49 skipped tests; Python 3.12 and 3.13 also passed.
Seven model signature review entries remain intentional positional-container
adaptations (models or members arrays). Identifier coverage is not a claim
of exhaustive argument portability or numerical execution parity. The separate
model-candidate static audit still reports six unverified entries; its scope
must not be conflated with the configuration identifier inventory.

### Final Phase 10 verification (2026-12-24)

Verified head: `d32ced12a2fc048af971340147e4ce8713269596` (PR #2251).

- CI run 51513437942, notebook schema run 51513437995, and documentation links run
  51513438040 all succeeded. Python 3.11: 6333 passed, 49 skipped.
- Configuration inventory: 445 direct contracts, 124 alias-only identifiers,
  two non-instantiable base classes, zero unverified and zero import-unavailable.
  Coverage of eligible identifiers is 569/569; alias-only does not imply that
  every alias is independently accepted as a configuration name.
- Seven positional-array adapters are explicitly recognized and regression-tested.
- Representative configured/native fit, posterior, classification probability,
  and acquisition parity tests passed.
- Notebook model candidate static audit: 86 static pipelines, 57 partial,
  zero unverified (143 total). Constructor aliases and replicate classmethods
  have regression tests. The actual mixed pairwise preference notebook cell
  executes in CI, including fitting, EUBO candidate selection and comparison.
- Static evidence does not establish execution of all notebook pipelines.
  Exhaustive numerical parity across every component and the 49 skipped tests
  are not claimed. These remain limitations of the evidence, not verified failures.

Phase 10 acceptance: complete for the configuration inventory and representative
execution audit scope. The verified head is ready for maintainer review and merge;
the final documentation-only commit still requires its own CI confirmation.
