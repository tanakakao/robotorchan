# Visualization extension — Phase 1 design and inventory

Audit snapshot: `3dcb900ea076f25ad729b96094e07f27dffc8595` (default-branch code search). This is a targeted audit, not an exhaustive notebook or runtime audit.

## Existing implementation and reuse

| Path | Existing contract | Decision |
| --- | --- | --- |
| src/robotorchan/benchmarks/comparative/visualization.py | PlotSeries, BenchmarkPlot, plot_single_objective, plot_constrained, plot_efficiency produce specifications | Preserve return types and imports; adapt to shared rendering, do not turn these into figure-returning functions |
| src/robotorchan/benchmarks/anytime_visualization.py | AnytimeSeries, prepare_anytime_series, plot_anytime_performance, save_anytime_plot | Reuse validated statistics; preserve caller-owned Axes and file-saving lifecycle |
| src/robotorchan/benchmarks/empirical/visualization.py | Empirical chart artifact rendering | Keep report-specific output and provenance; review implementation before migration |
| examples/notebooks/case_studies/_shared/results.py | Shared budget curves | Inspect and migrate only equivalent plots |
| examples/notebooks/65_decoupled_bo_basics.ipynb | Local posterior plotting | Candidate for common posterior API |
| examples/notebooks/79_temporal_forecasting.ipynb | Local forecast plotting | Candidate for forecast-result adapter |
| examples/notebooks/80_temporal_classification.ipynb | Local probability plotting | Candidate for classification-result adapter |
| src/robotorchan/study/study.py | Public trials, trials_dataframe, best_trial, available_trials, available_observations | Read trial snapshots; no private storage access or implicit fitting |
| src/robotorchan/study/trial.py | Scalar value, named observations, evaluation mask, costs and timestamps | Preserve missingness, states, output-specific availability |
| pyproject.toml | Matplotlib >=3.8 in examples extra; no dedicated plotting extra | Add optional plotting extras in Phase 2; core dependencies unchanged |

Search terms: matplotlib, plotly, def plot_, class Study. Search results are bounded; absence
of a match is not proof that no other implementation exists.

## External precedents

- [BoTorch overview](https://botorch.org/docs/overview) and
  [acquisition functions](https://botorch.org/docs/acquisition):
  use native model/posterior and acquisition interfaces.
- [Optuna visualization](https://optuna.readthedocs.io/en/stable/reference/visualization/index.html):
  dual rendering backends and study-level convenience functions.
- [Ax analyses](https://ax.dev/docs/analyses/):
  slice/contour and model diagnostics; avoid depending on unstable analysis internals.
- [scikit-optimize objective plots](https://scikit-optimize.readthedocs.io/en/latest/modules/generated/skopt.plots.plot_objective.html):
  distinguish partial dependence from fixed-coordinate slices.
- [scikit-learn PDP/ICE](https://scikit-learn.org/stable/modules/partial_dependence.html):
  distinguish marginal averaging and individual conditional predictions.

## Public API proposal

Use `robotorchan.visualization` in the core repository. No new factory registry,
Study type, model hierarchy or mandatory visualization dependencies. Direct native
BoTorch objects and raw tensors are first-class; Study adapters are optional.
Illustrative future calls (not implemented by this phase):

```python
from robotorchan.visualization import plot_posterior, plot_acquisition

ax = plot_posterior(model, X, train_X=train_X, train_Y=train_Y)
fig = plot_posterior(model, X, backend="plotly")
ax = plot_acquisition(acq_func, X)
```

Matplotlib is the default and returns Axes (document explicit exceptions for
multi-panel plots). Plotly returns Figure. Accept caller-provided ax or fig only
with matching backend. Reject incompatible options; do not silently switch
backends. No implicit show, save, close, global styling or fitting. Add
`visualization` (Matplotlib) and `visualization-plotly` extras; lazy import
backends and report the appropriate install command on missing dependencies.

## Data and rendering boundary

Keep numerical preparation independent of rendering. Start with a minimal
line/scatter/band representation; expand only for actual plot types. Inspect
existing PlotSeries and BenchmarkPlot compatibility before extracting shared
primitives; adapters are preferable to forcing benchmark semantics on general
data. Preserve existing public types and semantics. Do not create a universal
plot DSL or abstract class hierarchy. Prepared data carries axis labels, units,
series identity and uncertainty semantics; use CPU detached values at the
rendering boundary, not before model evaluation.

## Numerical contracts

- Accept user-space inputs; leave model transforms to native public APIs.
  Preserve model dtype/device, do not move or refit the model. Require evaluation
  mode or restore any temporary mode changes; no persistent mutation of model
  or acquisition settings.
- Posterior mean, variance and sampling are capability-dependent. Do not assume
  every Posterior supports all moments or Gaussian quantiles. Label Gaussian
  marginal credible intervals as such; sample quantiles for supported
  non-Gaussian distributions, with explicit sample count and reproducibility.
  Distinguish latent from observation-noise-inclusive predictions.
- Explicit output and batch selection when ambiguous; no blind squeeze.
  Bound grid size and chunk evaluations when valid. Joint posterior samples
  must preserve cross-point dependence (no independent chunk sampling).
- Acquisition grids are t-batches of q=1 candidates by default, not one giant
  q-batch. For q>1 require explicit joint sets or fixed companion candidates;
  no silent reinterpretation. Preserve pending points and sampler behavior.
  Gradient-dependent acquisitions need an explicit supported evaluation path.
- Slice plots require fixed coordinates for omitted dimensions. Partial
  dependence requires a supplied reference distribution/sample. Preserve
  categorical codes and discrete coordinates; no interpolated category order.
- Study history: completed finite scalar values only by default; use explicit
  optimization direction or existing public contract. Missing observations
  are not zeros. Do not assume named observations are jointly evaluated
  objectives. Pareto/HV accept aligned objective tensors and explicit
  directions/reference point; use native nondominance and HV utilities.
  Distinguish observed outcomes, predictions, feasibility and true regret.
  Never invent an optimum or a missing cost. For timed/decoupled plots,
  use explicit evaluation vs availability semantics.
- Calibration, residuals, forecast and design metrics should consume existing
  evaluation results where available; no new duplicate statistical algorithms.

## Roadmap and acceptance

| Phase | Scope |
| --- | --- |
| 1 | Targeted inventory, precedents, design and acceptance criteria |
| 2 | Optional dependencies, minimal shared data/rendering, compatibility adapters and tests |
| 3 | Posterior, sampling, covariance, kernel and prediction surfaces |
| 4 | Regression diagnostics, binary/multiclass/ordinal probabilities and calibration |
| 5 | Acquisition, candidates, evaluation grids and q-batch semantics |
| 6 | Optimization history, regret, Pareto, hypervolume and benchmark adapters |
| 7 | Mixed/high-dimensional slices, constraints, feasibility and trust regions |
| 8 | Active learning and Bayesian experimental design |
| 9 | Fidelity, costs, safety, preferences, transfer and decoupled evaluation |
| 10 | Forecasts, temporal decomposition and dynamic BO |
| 11 | Physics-informed, causal and assimilation result plots |
| 12 | Public API review, notebook migration, documentation and integration tests |

Each phase should normally be one coherent PR. Add tests for numerical data
against direct native computation, shape validation, both backends where
supported, absent optional dependencies, headless rendering, no implicit
show/fit, caller-owned figures and unchanged legacy APIs. Include CPU float32
and float64, optional CUDA, explicit batch/output selection, and representative
mixed categories. Test trace/artist data rather than relying on brittle
pixel snapshots. Document unsupported capabilities honestly. Use the existing
notebook authoring standard; migrate examples incrementally, without wholesale
rewrites. Do not add per-function CI workflows.

Phase 1 is documentation-only: no runtime changes and no claim of runtime
validation. Phase 2 must inspect remaining relevant implementations and
existing test conventions before extracting common code.

## Report-ready styling and reusable prepared data

All plotting functions must work with sensible defaults and permit local user
customization. Support common figure/axis options (size, title, labels, limits,
scale, ticks, legend, grid, fonts) and semantic per-series styling (color,
linewidth, linestyle, marker, size, alpha, colormap and colorbar). Expose
backend-specific keyword mappings for artists/traces/layout rather than
replicating every backend option. Validate conflicts and never silently discard
unsupported settings. Return native Axes/Figure objects for unrestricted edits
and native PNG/SVG/PDF export where the backend supports them.

Allow reusable style settings across plots; prefer native Matplotlib rc_context
and Plotly templates with a lightweight shared style mapping only if justified.
Explicit per-call options override reusable styles, which override defaults;
respect caller-owned axes and avoid persistent global style changes. Do not
force a font family or require proprietary fonts. Separate statistical options
(e.g. interval probability, output selection) from visual style.

Provide public preparation/rendering entry points for supported plot families
so a user can retain computed data and redraw with another style/backend
without repeating posterior evaluation, acquisition evaluation or sampling.
Document export of prepared numerical data in a portable form, including
metadata for uncertainty, units, and selected dimensions. Do not require
pandas or a new universal plotting DSL for this purpose.

Phase 2 acceptance includes default rendering, customized artists/traces,
caller-supplied axes/figures, reusable styling without global-state leakage,
style precedence and native post-editing. Later phases must retain these
contracts and provide at least one report-oriented example.

## Phase 2 usage

Install `robotorchan[visualization]` or `robotorchan[visualization-plotly]`.
The initial public API renders reusable line/scatter data and pointwise bands.

```python
from robotorchan.visualization import PlotData, PlotStyle, PlotSeries, render_plot

data = PlotData(
    (
        PlotSeries(
            "Prediction",
            (0, 1),
            (2, 3),
            lower=(1, 2),
            upper=(3, 4),
            interval_label="Pointwise interval",
        ),
    ),
    xlabel="Temperature [deg C]",
    ylabel="Response [MPa]",
)
ax = render_plot(data)
style = PlotStyle(figsize=(8, 5), font_size=14, grid=False)
ax = render_plot(data, style=style, series_kwargs={"Prediction": {"color": "navy"}})
ax.figure.savefig("report.svg", bbox_inches="tight")
fig = render_plot(data, backend="plotly", style=style, backend_kwargs={"template": "plotly_white"})
```

Use `data.to_dict()` for portable numerical results. Backend-specific options
are native kwargs; Matplotlib accepts rcParams, Plotly accepts layout options.
Shared style overrides take precedence over backend defaults; explicit artist
options override shared artist settings. Native post-editing remains available.
Plotly size is converted from inches to CSS pixels at 96 pixels/inch; static
Plotly export requires its own additional dependencies. The initial data model
accepts finite values only. Benchmark-specific missing/infinite scores remain
in the existing benchmark APIs until a dedicated adapter is implemented.


## Phase 3: Gaussian process visualization

The public GP helpers consume native models in evaluation mode, without
fitting or moving them. One-dimensional prediction plots sort distinct
coordinates and require all other input dimensions to remain fixed.
Observation overlays include only observations on the selected slice.
Use output_index explicitly for multi-output models. Batched model
posteriors are rejected rather than flattened.

```python
from robotorchan.visualization import (
    plot_covariance,
    plot_kernel,
    plot_posterior,
    plot_posterior_samples,
    plot_prediction_surface,
    prepare_posterior_data,
)

ax = plot_posterior(model, X_test, train_X=train_X, train_Y=train_Y)
data = prepare_posterior_data(model, X_test, interval=0.90)
ax = plot_posterior(data=data, mean_kwargs={"color": "navy"}, figsize=(8, 5))
fig = plot_posterior(data=data, backend="plotly")
ax = plot_posterior_samples(model, X_test, num_samples=5)
ax = plot_covariance(model, X_test, correlation=True)
ax = plot_kernel(model.covar_module, kernel_space_X)
ax = plot_prediction_surface(model_2d, bounds, kind="contour")
```

Gaussian marginal intervals use normal quantiles and a Gaussian posterior.
For a non-Gaussian posterior supporting moments and joint samples, select
interval_method="sample". Neither interval is a simultaneous band.
Observation noise is opt-in. Joint paths use one posterior draw across
all coordinates; users control PyTorch randomness outside the helper.
Covariance and kernel matrices use point indices, not physical coordinates.
Kernel inputs must already be in the kernel's own input space.

Surface plots support mean, variance and standard deviation, with explicit
fixed_values for omitted dimensions. Only continuous numeric axes are
supported at this stage. Pointwise evaluation is chunked as q=1 t-batches.
Both backends support heatmap, contour and surface rendering with native
field_kwargs (e.g. cmap or colorscale). Prepared data can be retained and
redrawn without repeating model evaluation. Prior draws, batched model
selection, categorical grids and lengthscale diagnostics are not included
in this initial GP implementation.


## Phase 4: regression and classification diagnostics

Regression parity and residual plots accept observed and predicted scalar
vectors, or a native regression model with X and Y. Residuals are actual
minus predicted. Use held-out data for generalization diagnostics; training
diagnostics are not evidence of out-of-sample performance.

```python
from robotorchan.visualization import (
    plot_calibration,
    plot_class_probability,
    plot_classification_uncertainty,
    plot_confusion_matrix,
    plot_decision_boundary,
    plot_ordinal_probability,
    plot_predicted_vs_actual,
    plot_reliability_diagram,
    plot_residuals,
)

ax = plot_predicted_vs_actual(model=model, X=X_test, Y=Y_test)
ax = plot_residuals(actual, predicted)
ax = plot_calibration(actual, lower, upper, levels)
ax = plot_class_probability(classifier, X_slice)
ax = plot_ordinal_probability(ordinal_model, X_slice, cumulative=True)
ax = plot_classification_uncertainty(classifier, X_slice, statistic="entropy")
ax = plot_decision_boundary(classifier_2d, bounds)
ax = plot_confusion_matrix(probabilities, targets, normalize=True)
ax = plot_reliability_diagram(probabilities, targets, n_bins=10)
```

Classification uses predict_proba, not the latent posterior. Class labels
are kept in the model's probability-column order. Cumulative probability
plots assume that this order is ordinal; nominal labels must not be treated
as an ordered response. Confusion and calibration targets are integer class
indices, not arbitrary label values. Confusion uses argmax predictions and
row-normalization leaves absent classes at zero. Reliability bins follow the
existing confidence ECE boundaries and omit empty bins; class_index selects
one-vs-rest reliability instead of top-label confidence. Regression coverage
uses supplied intervals, not a Gaussian approximation, and does not fit or
calibrate a model. Entropy is in nats and is not epistemic uncertainty;
mutual_information uses the native model capability when available.
Decision regions are discrete argmax indices; probability fields can be
drawn as contours. The initial decision grid uses continuous numeric axes.
All preparation functions return the existing reusable plot records; use
render_plot or render_field to restyle without re-evaluating a model.


## Phase 5: acquisition functions and candidates

The acquisition helpers accept the native callable directly. They neither
optimize the acquisition nor replace its pending points. By default each
grid coordinate is a separate t-batch with q=1. Fixed companion candidates
give a conditional joint acquisition slice; explicit joint sets can also
be compared without assigning a joint utility to individual points.

```python
from robotorchan.visualization import (
    plot_acquisition,
    plot_acquisition_batches,
    plot_acquisition_surface,
    plot_candidates,
    prepare_acquisition_data,
)

ax = plot_acquisition(acq_func, X_slice, candidates=next_X)
ax = plot_acquisition(acq_func, X_slice, companions=fixed_candidates)
ax = plot_acquisition_batches(acq_func, candidate_batches)
ax = plot_acquisition_surface(acq_func_2d, bounds, kind="contour", resolution=40)
ax = plot_candidates(next_X, observations=train_X, pending=pending_X)
data = prepare_acquisition_data(acq_func, X_slice)
fig = plot_acquisition(data=data, backend="plotly")
```

Grid inputs are user-space floating tensors matching the model dtype and
device. For omitted coordinates, provide a fixed slice explicitly. The
candidate projection instead displays two coordinates without filtering
omitted dimensions. A marker on a one-dimensional acquisition curve is
evaluated using the same companions as the curve; it is not a measured
objective value. Pending inputs supplied to the projection are display
data, not a request to change the acquisition's pending state.

The acquisition must produce one finite scalar per candidate set.
Log-acquisition values remain in log space; no exponentiation or
normalization is performed. Non-finite outputs are rejected rather than
silently substituted. The default evaluates all grid batches together;
optional chunk_size is intended only when the acquisition's sampling
and batch semantics permit independent chunks. Native samplers may
update their own caches; the plotting helpers do not reset them.
Use enable_grad=True for acquisitions requiring autograd during evaluation.
Specialized augmented-q or one-shot acquisition inputs must be supplied
explicitly via the joint-batch interface if supported by the callable.
No implicit candidate optimization or fitting is performed.

Phase 5 covers continuous numeric grids. Mixed categorical grids,
constraint overlays and trust regions remain in Phase 7.


## Phase 6: optimization history and multiobjective diagnostics

History accepts scalar objective values in evaluation order and an explicit
optimization direction. Study adaptation reads public trial snapshots only,
retains trial numbers, and excludes non-completed or missing scalar values.
Study direction is explicit because the current Study API has no public
direction accessor. Timed and decoupled histories require explicit aligned
data rather than guessing evaluation or arrival order.

```python
from robotorchan.visualization import (
    plot_anytime,
    plot_benchmark,
    plot_hypervolume,
    plot_optimization_history,
    plot_pareto_front,
    plot_regret,
)

ax = plot_optimization_history(study=study, direction="maximize")
ax = plot_optimization_history(values, direction="minimize", feasible=feasible)
ax = plot_regret(truth_values, optimum=known_optimum, direction="minimize")
ax = plot_pareto_front(Y, directions=("maximize", "minimize"))
ax = plot_hypervolume(Y, directions=("maximize", "minimize"), reference_point=reference)
fig = plot_benchmark(benchmark_plot, backend="plotly")
ax = plot_anytime(comparison_report)
```

Best-so-far and simple regret omit the undefined prefix before any feasible
observation. Regret requires a supplied known optimum and truth values;
no optimum or infeasible penalty is estimated. Cumulative regret requires
all observations feasible. Pareto dominance uses all objectives even when
the displayed coordinates are a two-dimensional projection. Original
objective coordinates are retained; orientation is internal. Hypervolume
uses BoTorch's exact dominated hypervolume with a fixed supplied reference
in original objective units and includes zero before any contributing point.
Exact prefix evaluation may be expensive for large datasets or many objectives.

Existing comparative benchmark specifications and anytime report statistics
are adapted without changing legacy return types. Nonfinite comparative
scores raise by default; an explicit omit policy splits finite segments
without fabricating missing values or bridging gaps. Existing benchmark
statistics and their provenance are not recomputed. All functions support
prepared data and the common native rendering options.


## Phase 7: mixed spaces, partial dependence and feasibility

Use the existing MixedVariableSpace to describe legal integer and categorical
values. Fixed slices require an explicit assignment for every omitted
dimension. Discrete axes use scatter plots and never evaluate interpolated
category codes. The continuous field helpers require two continuous axes.

```python
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.visualization import (
    plot_feasibility,
    plot_mixed_slice,
    plot_partial_dependence,
    plot_probability_of_feasibility,
    plot_trust_region,
)

space = MixedVariableSpace(bounds, categorical_values={2: [0, 1, 2]})
ax = plot_mixed_slice(
    model, bounds, dimension=2, variable_space=space, fixed_features={0: 0.5, 1: 0.5}
)
ax = plot_partial_dependence(model, bounds, train_X, dimension=0, variable_space=space)
ax = plot_feasibility(bounds, constraints=constraints, variable_space=space, fixed_features={2: 1})
ax = plot_probability_of_feasibility(
    probability, bounds, variable_space=space, fixed_features={2: 1}
)
ax = plot_trust_region(strategy.trust_region_bounds())
```

The mixed slice supports posterior mean, standard deviation, variance and
native q=1 acquisition evaluation. Partial dependence averages posterior
means over the explicit reference sample; optional ICE displays individual
conditional expectations. Neither diagnostic establishes causal effects or
guarantees feasible feature combinations.

Deterministic feasibility uses the existing candidate constraint resolver
and violation evaluator, including direct BoTorch-style arguments. It
supports intra-point linear and nonlinear constraints, with explicit
equality tolerances. Inter-point constraints require joint candidates and
are rejected by the pointwise field. Predictive feasibility accepts a
callable returning one probability per candidate, without imposing a
joint-probability factorization. Supply the desired probability aggregation
explicitly if multiple uncertain constraints exist.

Trust-region projections consume already-computed native bounds, including
multiple regions, without changing optimizer state. The projected rectangle
does not prove feasibility in omitted coordinates. Continuous grids can miss
thin equality-constrained feasible sets; this is a diagnostic, not a
constraint solver. Numerical data preparation is separate from rendering
and the existing backend style options remain available.


## Phase 8: active learning and Bayesian experimental design

Use existing acquisition plots for pointwise information gain, entropy,
variance, BALD and other native acquisition scores. Use candidate projection
for experimental locations. Joint designs must retain the q dimension;
their utility is not decomposed into individual point contributions.

```python
from robotorchan.visualization import (
    plot_design_covariance,
    plot_design_scores,
    plot_integrated_uncertainty,
    plot_learning_curve,
    plot_parameter_information,
    plot_parameter_uncertainty,
    plot_pool_scores,
    plot_uncertainty_reduction,
)

ax = plot_learning_curve({"AL": al_rmse, "Random": random_rmse}, metric="RMSE")
ax = plot_pool_scores(pool_scores, selected_indices=selected)
ax = plot_uncertainty_reduction(before_model, after_model, X_slice)
ax = plot_integrated_uncertainty(model_snapshots, reference_X)
ax = plot_design_scores(design_acquisition, candidate_designs)
ax = plot_parameter_information(sensitivities, prior_covariance, noise_covariance)
ax = plot_parameter_uncertainty(sensitivity, prior_covariance, noise_covariance)
ax = plot_design_covariance(sensitivity, prior_covariance, noise_covariance)
```

Learning curves accept aligned checkpoints or repeated runs. The optional
interval is an empirical central quantile interval across runs, not a
confidence interval for the mean. Pool selection indices refer to the
original unsorted pool. Integrated uncertainty is a normalized weighted
mean latent variance over explicit reference points, not a volume integral.
Model snapshots must already be fitted; negative uncertainty reductions
are retained. No fantasy, conditioning or refitting is performed.

Gaussian parameter diagnostics reuse gaussian_parameter_information_gain
and gaussian_parameter_posterior_covariance. Information gain is joint
and in nats, and covariance updates are outcome-independent under the
linear Gaussian assumptions of the existing functions. For nonlinear
calibration this is a local approximation, not a realized posterior.
Other design criteria, including A/E/c/G/I optimality, cost and robust
design, use the native acquisition score directly in its own units.
All new plots retain the common prepared-data and native styling contract.


## Phase 9: advanced Bayesian optimization diagnostics

Fidelity comparisons replace one explicit fidelity coordinate on a fixed
slice and evaluate the existing model at each supplied legal fidelity.
The input coordinates and model are not transformed or fitted by plotting.
For fidelity-specific acquisition values, use the existing acquisition
slice helpers with the fidelity coordinate fixed.

```python
from robotorchan.visualization import (
    plot_budget,
    plot_cost_history,
    plot_cost_performance,
    plot_decoupled_mask,
    plot_decoupled_observations,
    plot_fidelity,
    plot_preference_comparisons,
    plot_preference_probability,
    plot_safety,
    plot_transfer_weights,
)

ax = plot_fidelity(model, X_slice, [0.2, 0.5, 1.0], fidelity_dim=2)
ax = plot_cost_history(actual_costs, predicted_costs=estimated_costs)
ax = plot_cost_performance(values, actual_costs, direction="maximize")
ax = plot_budget(budget_snapshots)
ax = plot_safety(safety_model, bounds, safety_constraints)
ax = plot_preference_comparisons(preference_model.raw_datapoints, preference_model.raw_comparisons)
ax = plot_preference_probability(pair_probabilities)
ax = plot_transfer_weights(model=rgpe_model)
ax = plot_decoupled_mask(study=study)
ax = plot_decoupled_observations(Y, observed_mask)
```

Actual and predicted costs remain distinct. Cost-aware best-so-far uses
actual cumulative cost, including infeasible evaluations, and omits the
prefix before any feasible observation. Budget snapshots read the existing
public CostBudget properties; callers must capture distinct snapshots,
not repeated references to one mutable ledger.

Safety fields reuse safety_confidence_bounds and either show the joint
posterior accepted mask or one constraint's confidence margin in its
original units. They do not guarantee real-world safety or combine margins
with different physical units. Preference comparisons preserve ordered
winner/loser indices. Probability matrices are caller-supplied, not
approximated from marginal utility means. Latent utility curves can use
the existing posterior plotting API. Transfer weight trajectories preserve
normalized source/target weights without claiming causal relevance.

Decoupled status matrices distinguish unselected, unresolved, observed,
and failed outputs. The Study adapter uses public trial snapshots in
registration order, not arrival order. Missing outcomes are not imputed
as zero; the observation scatter plots include only masked observed
values. Outputs with different units should be plotted separately or
normalized by the caller. Explicit temporal availability-clock plots
remain in Phase 10. All new plots use the shared preparation and rendering
contract.


## Phase 10: temporal forecasts and dynamic optimization

Forecast plots accept native ForecastResult and ClassificationForecastResult
objects without fitting or resampling. Select one origin and task before
plotting, and explicitly select a channel for multi-channel regression.
Time coordinates are numerical and supplied by the caller.

```python
from robotorchan.visualization import (
    plot_classification_forecast,
    plot_decomposition,
    plot_dynamic_history,
    plot_dynamic_regret,
    plot_evaluation_timeline,
    plot_forecast,
    plot_forecast_metrics,
)

ax = plot_forecast(forecast_result, future_times, interval=0.95, trajectories=10)
ax = plot_classification_forecast(classification_result, future_times)
ax = plot_forecast_metrics(metrics, metric="rmse")
ax = plot_decomposition(components, times, interval=0.95)
ax = plot_dynamic_regret(outcomes, oracle, times=evaluation_times)
ax = plot_dynamic_history(dynamic_result, statistic="training_counts")
ax = plot_evaluation_timeline(history, decision_time=current_time)
```

Regression intervals default to absent. When requested, empirical marginal
quantiles require existing joint samples; Gaussian moment intervals are an
explicit approximation. Trajectory lines preserve the original joint draws.
Missing observed targets are omitted rather than imputed. Native forecast
metrics retain gaps where there are no observed targets.

Additive decomposition accepts native component posterior moments or a
fitted compatible model with explicit inputs. The total variance includes
all cross-component covariance terms. The plots do not assume independent
conditioned components.

Dynamic regret delegates to the existing same-time oracle metric. Its
cumulative value is a sum over evaluations, not a time integral. Dynamic
history uses the decision clock for training counts, drift and trust-region
lengths, the target clock for candidates, and availability for outcomes.
Batch positions remain separate. Temporal evaluation timelines distinguish
start, completion and output-specific arrival events; an explicit cutoff
hides future events even when the archive contains them. All renderers
reuse the existing styling and prepared-data contract.


## Phase 11: physical, causal and assimilation diagnostics

Physical model predictions and corrected predictions are supplied in the
same original output units. Plotting does not refit a physical model,
GP discrepancy, or calibration posterior.

```python
from robotorchan.visualization import (
    plot_assimilation,
    plot_assimilation_uncertainty,
    plot_calibration_trace,
    plot_causal_graph,
    plot_identifiability,
    plot_intervention_effect,
    plot_parameter_posterior,
    plot_physics_prediction,
    plot_physics_residual,
)

ax = plot_physics_prediction(coordinates, physical, corrected, observed=observed)
ax = plot_physics_residual(coordinates, physical, observed, corrected=corrected)
ax = plot_calibration_trace(mcmc_result, parameter=0)
ax = plot_parameter_posterior(mcmc_result, parameter=0)
ax = plot_identifiability(identifiability_result)
ax = plot_causal_graph(graph)
ax = plot_intervention_effect(levels, intervention_samples, interval=0.95)
ax = plot_assimilation(filter_result, times, state=0, interval=0.95)
ax = plot_assimilation_uncertainty(filter_result, times, state=0)
```

Calibration traces preserve chain and draw order. Marginal posterior plots
show empirical CDFs, not kernel density estimates. Parameters remain in
inference coordinates; transformed physical units must be supplied by the
caller. Singular values and rank are native local identifiability diagnostics.

DAGs preserve declared nodes and directed edges with a deterministic layered
layout, including isolated nodes. The graph-specific renderer returns native
Axes or Figure objects and supports node/edge styling without requiring
NetworkX. Intervention plots accept draws from actual do-intervention
queries, such as the public sample_interventions method. Their marginal
quantile intervals are not simultaneous bands or observational conditional
distributions.

Assimilation plots accept predicted and filtered state moments from native
Kalman and ensemble results. Optional intervals are Gaussian moment-based
approximations. Reference states are not sensor observations unless mapped
to the same state coordinates. Signed uncertainty reductions are retained.
Smoothing and variational assimilation use the entire window and must not
be represented as past-only filtering. Their trajectories are not implicitly
substituted for filtered moments.
