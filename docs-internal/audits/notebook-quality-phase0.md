# Notebook quality audit — Phase 0

Baseline tree: `250630bf7b13c1fa89568957f16c52c0c5fa761e` (main). Complete recursive inventory: 144 notebooks.

## Review protocol

Review one notebook at a time; group related changes in a PR. Compare every code cell against current public APIs, native BoTorch usage and tests. Review mathematical assumptions, notation, prose sequence, headings, code/prose agreement, plots, reproducibility, dependencies and result interpretation. Preserve legitimate native and factory routes. Review mixed-variable examples across all phases. Check visualization and AI integration wherever relevant; Phase 13 is a cross-cutting coverage check, not a separate inventory group. Check Bayesian experimental design wherever present, including research workflows; do not infer missing coverage from filenames alone.

Reuse `scripts/audit_notebook_pipeline.py` for static evidence. Static evidence is not execution evidence. Run each notebook from a fresh kernel in order, record environment, commit, command and result; document optional dependencies, skips and external-data blockers. CI success alone does not establish notebook execution. Never mark an unexecuted notebook as fully verified. Preserve historical audit records. Record findings, changes, PR and execution evidence per notebook; mark complete only after all applicable checks pass. Use N/A with justification. Final reconciliation must detect added, removed or renamed notebooks and verify index links and cross-notebook consistency.

## Inventory and review queue

All rows start pending (P). A = API; T = theory; W = writing; E = execution; PR = evidence link or PR. Counts are baseline counts, not current completion claims.

### Phase 1: Introduction (1)

| Notebook path | A | T | W | E | PR |
| --- | --- | --- | --- | --- | --- |
| `examples/notebooks/01_single_task_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 1 |

### Phase 2: Regression and surrogate models (22)

| Notebook path | A | T | W | E | PR |
| --- | --- | --- | --- | --- | --- |
| `examples/notebooks/02_mixed_single_task_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/03_multi_fidelity_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/04_multitask_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/05_model_list_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/06_variational_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/07_saas_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/08_map_saas_and_additive_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/09_structured_output_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/10_hierarchical_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/11_heterogeneous_multitask_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/12_contextual_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/13_robust_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/14_robust_observation_models.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/15_noise_models.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/16_uncertain_input_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/17_nonstationary_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/18_reduced_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/19_neural_reduction_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/20_reduced_multitask_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/21_mixed_reduced_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/22_expressive_surrogate_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |
| `examples/notebooks/23_non_gp_surrogates.ipynb` | Reviewed | Revised | Revised | Passed | Phase 2 |

### Phase 3: Classification (6)

| Notebook path | A | T | W | E | PR |
| --- | --- | --- | --- | --- | --- |
| `examples/notebooks/26_classification_active_learning.ipynb` | Reviewed | Revised | Revised | Passed | Phase 3 |
| `examples/notebooks/27_binary_classification_extensions.ipynb` | Reviewed | Revised | Revised | Passed | Phase 3 |
| `examples/notebooks/28_classification_robust_uncertain.ipynb` | Reviewed | Revised | Revised | Passed | Phase 3 |
| `examples/notebooks/29_classification_probability_layers.ipynb` | Reviewed | Revised | Revised | Passed | Phase 3 |
| `examples/notebooks/30_multiclass_classification_active_learning.ipynb` | Reviewed | Revised | Revised | Passed | Phase 3 |
| `examples/notebooks/31_ordinal_classification_active_learning.ipynb` | Reviewed | Revised | Revised | Passed | Phase 3 |

### Phase 4: Acquisition and optimization (6)

| Notebook path | A | T | W | E | PR |
| --- | --- | --- | --- | --- | --- |
| `examples/notebooks/32_standard_acquisition.ipynb` | Reviewed | Revised | Revised | Passed | Phase 4 |
| `examples/notebooks/36_objective_posterior_transform.ipynb` | Reviewed | Revised | Revised | Passed | Phase 4 |
| `examples/notebooks/37_posterior_sampling.ipynb` | Reviewed | Revised | Revised | Passed | Phase 4 |
| `examples/notebooks/38_acquisition_initialization.ipynb` | Reviewed | Revised | Revised | Passed | Phase 4 |
| `examples/notebooks/39_acquisition_optimization.ipynb` | Reviewed | Revised | Revised | Passed | Phase 4 |
| `examples/notebooks/40_batch_async_fantasization.ipynb` | Reviewed | Revised | Revised | Passed | Phase 4 |

### Phase 5: Multi-objective and constrained BO (5)

| Notebook path | A | T | W | E | PR |
| --- | --- | --- | --- | --- | --- |
| `examples/notebooks/33_multiobjective_acquisition.ipynb` | Reviewed | Revised | Revised | Passed | Phase 5 |
| `examples/notebooks/41_outcome_constrained_bo.ipynb` | Reviewed | Revised | Revised | Passed | Phase 5 |
| `examples/notebooks/42_nonlinear_candidate_constraints.ipynb` | Reviewed | Revised | Revised | Passed | Phase 5 |
| `examples/notebooks/43_heterogeneous_constrained_bo.ipynb` | Reviewed | Revised | Revised | Passed | Phase 5 |
| `examples/notebooks/61_heterogeneous_classification_constraints.ipynb` | Reviewed | Revised | Revised | Passed | Phase 5 |

### Phase 6: Combinatorial BO (1)

| Notebook path | A | T | W | E | PR |
| --- | --- | --- | --- | --- | --- |
| `examples/notebooks/53_combinatorial_bayesian_optimization.ipynb` | Reviewed | Revised | Revised | Passed | Phase 6 |

### Phase 7: Robust, high-dimensional, cost-aware, safe and decoupled BO (8)

| Notebook path | A | T | W | E | PR |
| --- | --- | --- | --- | --- | --- |
| `examples/notebooks/47_turbo_trust_region.ipynb` | Reviewed | Revised | Revised | Passed | Phase 7 |
| `examples/notebooks/48_robust_input_perturbation.ipynb` | Reviewed | Revised | Revised | Passed | Phase 7 |
| `examples/notebooks/49_multifidelity_cost_aware.ipynb` | Reviewed | Revised | Revised | Passed | Phase 7 |
| `examples/notebooks/50_safe_bo_usage_guide.ipynb` | Reviewed | Revised | Revised | Passed | Phase 7 |
| `examples/notebooks/51_safe_bo_mixed_q_batch.ipynb` | Reviewed | Revised | Revised | Passed | Phase 7 |
| `examples/notebooks/65_decoupled_bo_basics.ipynb` | Reviewed | Revised | Revised | Passed | Phase 7 |
| `examples/notebooks/66_decoupled_cost_mixed_multifidelity.ipynb` | Reviewed | Revised | Revised | Passed | Phase 7 |
| `examples/notebooks/67_decoupled_heterogeneous_classification.ipynb` | Reviewed | Revised | Revised | Passed | Phase 7 |

### Phase 8: Active learning, UQ and sensitivity (5)

| Notebook path | A | T | W | E | PR |
| --- | --- | --- | --- | --- | --- |
| `examples/notebooks/34_active_learning_acquisition.ipynb` | Pending | Pending | Revised | Pending | Phase 8 |
| `examples/notebooks/35_regression_active_learning.ipynb` | Pending | Pending | Revised | Pending | Phase 8 |
| `examples/notebooks/101_uncertainty_quantification.ipynb` | Pending | Revised | Revised | Pending | Phase 8 |
| `examples/notebooks/102_sensitivity_analysis.ipynb` | Pending | Revised | Revised | Pending | Phase 8 |
| `examples/notebooks/103_uq_active_learning_robust_bo.ipynb` | Pending | Revised | Revised | Pending | Phase 8 |

### Phase 9: Temporal models and dynamic BO (21)

| Notebook path | A | T | W | E | PR |
| --- | --- | --- | --- | --- | --- |
| `examples/notebooks/70_temporal_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/71_additive_temporal_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/72_temporal_regimes.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/73_gp_narx.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/74_state_space_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/75_multioutput_spatiotemporal_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/76_robust_temporal_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/77_scalable_temporal_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/78_online_temporal_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/79_temporal_forecasting.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/80_temporal_classification.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/81_dynamic_bo.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/82_temporal_active_learning.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/83_dynamic_multiobjective.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/84_temporal_heterogeneous_decoupled.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/85_temporal_transfer_bo.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/86_temporal_causal_bo.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/87_temporal_contextual_bo_al.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/88_temporal_combinatorial_bo_al.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/89_temporal_mixed_bo_al.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |
| `examples/notebooks/90_dynamic_multi_region_bo.ipynb` | Reviewed | Revised | Revised | Passed | Phase 9 |

### Phase 10: Physics-informed models (9)

| Notebook path | A | T | W | E | PR |
| --- | --- | --- | --- | --- | --- |
| `examples/notebooks/92_physics_informed_foundation.ipynb` | Reviewed | Revised | Revised | Passed | Phase 10 |
| `examples/notebooks/93_physics_discrepancy.ipynb` | Reviewed | Revised | Revised | Passed | Phase 10 |
| `examples/notebooks/94_physics_kernels.ipynb` | Reviewed | Revised | Revised | Passed | Phase 10 |
| `examples/notebooks/95_physics_derivatives.ipynb` | Reviewed | Revised | Revised | Passed | Phase 10 |
| `examples/notebooks/96_physics_operators.ipynb` | Reviewed | Revised | Revised | Passed | Phase 10 |
| `examples/notebooks/97_physics_calibration.ipynb` | Reviewed | Revised | Revised | Passed | Phase 10 |
| `examples/notebooks/98_physics_multifidelity.ipynb` | Reviewed | Revised | Revised | Passed | Phase 10 |
| `examples/notebooks/99_physics_symbolic.ipynb` | Reviewed | Revised | Revised | Passed | Phase 10 |
| `examples/notebooks/100_physics_temporal.ipynb` | Reviewed | Revised | Revised | Passed | Phase 10 |

### Phase 11: Preference, transfer, causal and contextual BO (5)

| Notebook path | A | T | W | E | PR |
| --- | --- | --- | --- | --- | --- |
| `examples/notebooks/24_pairwise_gp.ipynb` | Reviewed | Revised | Revised | Passed | Phase 11 |
| `examples/notebooks/25_mixed_preference_bo.ipynb` | Reviewed | Revised | Revised | Passed | Phase 11 |
| `examples/notebooks/52_transfer_bayesian_optimization.ipynb` | Reviewed | Revised | Revised | Passed | Phase 11 |
| `examples/notebooks/58_causal_bayesian_optimization.ipynb` | Reviewed | Revised | Revised | Passed | Phase 11 |
| `examples/notebooks/60_contextual_bayesian_optimization.ipynb` | Reviewed | Revised | Revised | Passed | Phase 11 |

### Phase 12: Factories and workflows (7)

| Notebook path | A | T | W | E | PR |
| --- | --- | --- | --- | --- | --- |
| `examples/notebooks/44_sequential_bo_workflow.ipynb` | Reviewed | Revised | Revised | Passed | Phase 12 |
| `examples/notebooks/45_end_to_end_workflows.ipynb` | Reviewed | Revised | Revised | Passed | Phase 12 |
| `examples/notebooks/46_study_ask_tell_mixed_q_batch.ipynb` | Reviewed | Revised | Revised | Passed | Phase 12 |
| `examples/notebooks/62_unified_factories.ipynb` | Reviewed | Revised | Revised | Passed | Phase 12 |
| `examples/notebooks/63_capability_recommendation.ipynb` | Reviewed | Revised | Revised | Passed | Phase 12 |
| `examples/notebooks/68_decoupled_study_async.ipynb` | Reviewed | Revised | Revised | Passed | Phase 12 |
| `examples/notebooks/91_temporal_factory.ipynb` | Reviewed | Revised | Revised | Passed | Phase 12 |

### Phase 14: Case studies and research workflows (40)

| Notebook path | A | T | W | E | PR |
| --- | --- | --- | --- | --- | --- |
| `examples/notebooks/case_studies/active_learning/corn_nir_moisture_active_learning.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/active_learning/fegapd_xrd_peak_boundary.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/active_learning/rice_variety_binary.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/active_learning/steel_defect_multiclass.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/active_learning/wine_quality_ordinal.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/engineering/airfoil_noise_optimization.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/engineering/building_energy_optimization.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/engineering/yacht_resistance_optimization.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/engineering/yacht_speed_robust_optimization.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/manufacturing/concrete_binary_quality.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/manufacturing/concrete_process_window.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/manufacturing/concrete_slump_constrained.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/manufacturing/corn_nir_band_selection.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/manufacturing/htem_thin_film_process_multiobjective.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/manufacturing/lpbf_optical_regime_active_learning.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/manufacturing/lpbf_titanium_process_transfer.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/manufacturing/nasa_milling_wear_temporal_learning.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/manufacturing/p3ht_cnt_conductivity_optimization.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/materials/concrete_strength_optimization.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/materials/jarvis_band_gap_multi_fidelity.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/materials/materials_project_dielectric_screening.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/materials/superconductor_composition.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/materials/superconductor_high_dimensional.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/materials/titanium_decoupled_measurement.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/materials/titanium_multiobjective.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/materials/wbm_oxide_cost_aware_screening.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/temporal/air_quality_decoupled_temporal_al.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/temporal/air_quality_forecasting.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/temporal/air_quality_future_classification.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/temporal/air_quality_narx.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/temporal/air_quality_temporal_al.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/temporal/beijing_multioutput_forecast.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/temporal/beijing_sensor_gap_reconstruction.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/temporal/beijing_spatiotemporal_gp.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/temporal/household_power_decomposition.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/temporal/household_power_forecasting.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/temporal/hydraulic_condition_estimation.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/temporal/power_online_gp.ipynb` | P | P | P | P | — |
| `examples/notebooks/case_studies/temporal/power_scalable_gp.ipynb` | P | P | P | P | — |
| `examples/notebooks/research_workflows/dielectric_ceramic_experiment_design.ipynb` | P | P | P | P | — |

### Phase 15: Benchmark notebooks (8)

| Notebook path | A | T | W | E | PR |
| --- | --- | --- | --- | --- | --- |
| `benchmarks/notebooks/causal_bo.ipynb` | P | P | P | P | — |
| `benchmarks/notebooks/cross_library_comparison.ipynb` | P | P | P | P | — |
| `benchmarks/notebooks/decoupled_bo.ipynb` | P | P | P | P | — |
| `benchmarks/notebooks/heterogeneous_bo.ipynb` | P | P | P | P | — |
| `benchmarks/notebooks/high_dimensional_bo.ipynb` | P | P | P | P | — |
| `benchmarks/notebooks/safe_bo.ipynb` | P | P | P | P | — |
| `benchmarks/notebooks/turbo_multi.ipynb` | P | P | P | P | — |
| `benchmarks/notebooks/unified_study.ipynb` | P | P | P | P | — |

## Final gate

Phase 13: cross-cutting visualization and AI integration review. Phase 15: benchmark review and final inventory, execution and documentation reconciliation. Numbering gaps are not defects without checking the index and history.

## Phase 1 review record

- Inspected all 35 cells against the SingleTaskGP wrapper, its tests and visualization exports and implementations.
- Preserved native qLogEI and robotorchan fitting and optimizer APIs; clarified MC sampling, pointwise latent credible intervals and inferred observation noise.
- Continued the BO loop from the first evaluated candidate; separated candidate generation and evaluation; added shape, bounds, finite-value and evaluation-count assertions.
- Used the full search interval for visualization, fitted the appendix model, and standardized Japanese section headings.
- Cleared stored outputs; fresh-kernel execution and CI evidence remain pending. No performance or coverage guarantee is claimed.

## Phase 2 initial review (02–05)

- 02: continue from the first observation, display uncertainty, validate subsequent categorical candidates before evaluation.
- 03: correct fidelity column numbering.
- 04: remove duplicate numbered headings and distinguish separate objectives from statistical independence.
- 05: identify posterior-mean reference partition as approximate, remove unused standard deviation, align plot range.
- API cross-checks, remaining notebooks and fresh-kernel execution are pending; keep related changes in the same Phase 2 PR.

### Phase 2 follow-up (06–09)

- 06: remove unused loaders, clarify noisy incumbent and check finite posterior moments.
- 07: include between-MCMC-component variance; distinguish moment bands from mixture quantiles.
- 08: restore section numbering and clarify ensemble moment bands.
- 09: distinguish training spectrum at another design from validation truth; check HOGP shape and finiteness.
- These are initial corrections; API cross-checks and fresh-kernel execution remain pending.

### Phase 2 follow-up (10–15)

- 10–12: clarify conditional and contextual decision semantics; organize headings.
- 13: repair five obsolete notebook references using current inventory paths.
- 14: distinguish training duration from convergence and greedy selection from robust optimization.
- 15: state independent replicate assumption and distinguish greedy selection from information-based remeasurement.
- Initial prose corrections only; API cross-checks and execution remain pending.

### Phase 2 follow-up (16–23)

- 16–17: clarify categorical uncertainty and local smoothness assumptions.
- 18: correct three stale notebook references and nest candidate examples.
- 19–21: clarify reducer leakage, original-space constraints and task semantics.
- 22–23: reconcile training description with actual short training and explain empirical ensemble acquisition.
- Initial corrections cover all 22 Phase 2 notebooks. Detailed API checks and fresh-kernel execution remain pending.

### Phase 2 second-pass corrections (02, 04, 05)

- 02: validate initial candidate before objective evaluation and assert four appended observations; checked plot_posterior interval parameter against visualization implementation.
- 04: carry forward evaluated candidates in both long-format and block-design loops.
- 05: correct nondominance definition.
- These are targeted source checks, not full API or execution verification.

### Phase 2 second-pass corrections (03, 06–08)

- 03: use target-fidelity observations for EI incumbent; display estimated MFKG evaluation cost.
- 06: remove redundant training status cell and validate candidates before evaluation.
- 07: validate finite posterior mean and objective; validate candidate before evaluation.
- 08: distinguish ensemble moment bands from Gaussian marginal intervals and assert shapes and finite values.
- Full API and fresh-kernel execution checks remain pending.

### Phase 2 second-pass corrections (09–15)

- 09–12: structured output shape checks, candidate validation before evaluation, contextual plot shape and finite checks.
- 13: replace raw observed maxima with posterior-mean plug-in incumbents across single-task, refit, mixed and target-task examples; explain limitations.
- 14–15: finite candidate score checks and remove redundant plotting calculations.
- Targeted source review only; full API and fresh-kernel execution remain pending.

### Phase 2 second-pass corrections (16–23)

- 16–17: remove duplicate prediction calculations, validate finite scores, align category probabilities with selected candidate, clarify moment bands.
- 18–21: correct fit description and benchmark link, validate original-space bounds for reduced models and task/category candidates.
- 22–23: validate candidate bounds and finite acquisition scores, clarify moment-band labeling.
- All 22 Phase 2 notebooks now have targeted second-pass revisions; full API and fresh-kernel execution gates remain pending.

### Phase 1–2 execution evidence (2026-12-25)

- Tested revision: `8881e8c143ef13bac0a299d83f4472a8840d4770` (PR #2256). Python 3.11, Ubuntu, BoTorch notebook CI, fresh notebook execution via `examples/run_notebooks.py`.
- Explicit execution-completion log entries verified for every notebook 01–23, not merely aggregate CI status.
- Shard 0 (job 159968182383): 01, 05, 11, 15, 19; shard 1 (159968182458): 02, 06, 12, 16, 20; shard 2 (159968182547): 03, 08, 13, 17, 21; shard 3 (159968182726): 04, 10, 14, 18.
- Dedicated jobs: SAAS 07 (159968182236), structured 09 (159968182391), expressive/non-GP 22–23 (159968182308), reduced 18 (159968182305), neural reduced 19 (159968182560).
- Notebook 16 regression fixed by computing the comparison mean in its own cell; subsequent shard execution passed.
- All applicable checks succeeded (45 success, one manual job skipped). Execution evidence applies to the tested revision; subsequent notebook changes require revalidation. Phase 2 detailed public API review remains pending.

### Phase 2 final structural and public-name review (2026-12-25)

- Corrected duplicate and missing section numbers in 04, 07, 11 and 18; numbered instructional sections in 14–17, 19, 22 and 23. Introductory and summary headings remain unnumbered. These changes are Markdown-only.
- Compared top-level `from robotorchan.models/optim/visualization/reduction import ...` names (including parenthesized imports) in 02–19 and 21–23 against the corresponding package initializers; no missing names found by this textual check. Notebook 20 uses `PCAMultiTaskGP` and `optimize_acqf`, also present in the reviewed API set.
- Latest notebook revision `fa0fc9119a53b9b681391300e03c96a3fdac36d9`: 45 successful checks, one manual job skipped, zero failures. Earlier per-notebook execution logs remain recorded above.
- This is a public-name and runtime compatibility check, not an exhaustive signature or semantic audit of every call. Detailed API review remains pending; do not infer full API completion from CI alone.

### Phase 2 targeted API semantics follow-up (02–03)

- 02: clarified smoothed Monte Carlo qLogEI versus analytic EI, retained direct categorical specification and reusable variable space examples, added loop candidate shape and finite observation checks.
- 03: aligned fitting prose with the public fit-first fallback implementation and moved target-fidelity and bounds checks before objective evaluation in additional surrogate examples.
- Notebook code changed; previous execution evidence is historical for these two notebooks until CI reruns. Detailed signature review remains open.

### Phase 2 model-specific fitting review (04–23)

- Inspected training call sites in notebooks 04–23. In 08, ALEBO now uses its public multi-start `fit(restarts=2)` rather than a single MLL fit; MAP-SAAS refit uses public `fit()`. Mixed OAK validates category and shape before evaluation.
- In 15, finite pool-score validation was added. An attempted switch to `fit()` failed because the runtime capability flag is false; the native MLL route was restored. Joint heteroskedastic models retain explicit Adam training because their public interface exposes `training_loss()` rather than `fit()`.
- This targeted review covers fitting call sites, not every constructor or acquisition keyword. Latest changed notebook execution remains to be verified.

- CI correction: shard 0 job 160108278849 at `634c17c` failed in notebook 15 with UnsupportedModelOperationError. Restored native MLL training in `6f45e81422eca9b73f418606a59a81b1d6688cc4`; retained finite score validation. Revalidation pending. Inheritance alone does not establish fit support.

### Phase 2 closing review (2026-12-26)

- Reviewed mixed-space, fixed-feature and backend keyword call sites across 02–23 against the public optimize_acqf signature and dispatch implementation. Direct categorical specification and reusable variable spaces are supported alternatives; fixed features can be merged with discrete configurations. No additional correction identified in this targeted review.
- Latest tested revision `fcead86c61455a003022e6a49c4c190f99eb606a`: 44 successful checks, one skipped, no failures. This supersedes the failed replicate-fidelity fit attempt.
- Phase 2 acceptance scope: individual notebook review and revisions, targeted public API name/fitting/search review, structural review and successful notebook CI. Exhaustive semantic verification of every constructor keyword and numerical calibration is not claimed; these are ongoing maintenance concerns rather than a new blocking audit phase.
- Phase 2 recommended for closure after this ledger-only commit passes CI. No further notebook changes required by the targeted closing review.

### Phase 2 acceptance and replicate multi-fidelity fit extension (2026-12-26)

- Explicit fit opt-in was added to ReplicateNoiseMultiFidelityGP at `761037f`; regression tests cover data and iteration fidelity, posterior, acquisition, replicate data preservation and subclass opt-in. Notebook 15 now uses public fit. This supersedes the earlier native MLL fallback, which remains available.
- Final implementation revision `2f99f46025459863dca5a76e689dfd59f66ad320`: 44 successful checks, zero failures, one optional manual check skipped. Python 3.11–3.13 and all notebook shards succeeded; PR mergeable.
- Phase 2 accepted within the targeted review scope defined above. API Reviewed denotes risk-based public API review, not exhaustive numerical or keyword validation. Ledger-only update requires normal CI before merge.

### Phase 3 initial review (26, 28, 29)

- Surveyed headings and selected classification learning/acquisition call sites across all six notebooks. Added candidate bounds, finite acquisition and binary-label checks in 26; stable categorical entropy using xlogy and finite pool scores in 28; finite and shape checks for ensemble selection in 29. Detailed theory/API review and fresh execution remain pending. 27, 30 and 31 have not yet been revised.

### Phase 3 initial follow-up (27, 30, 31)

- 27: validate continuous and mixed q-batch shape, bounds, category and finite acquisition before label acquisition.
- 30: fit a final model after both acquired labels; compare initial and final models on the same holdout, with final model used for the confusion matrix.
- 31: clarify normalized RPS and modal-class MAE versus posterior-median decisions; validate holdout probabilities and clarify basic-section heading hierarchy.
- Initial targeted revisions now cover all six notebooks; detailed API/theory review and execution verification remain pending.

### Phase 3 second-pass evidence

- Revision `60e5a79`: 46 successful CI checks, no failures. Corrected stale workflow descriptions in 26 and 29, removed unused probability variable in 28, numbered 24 advanced headings in 30/31.
- Checked direct imports from robotorchan.models.classification against explicit __all__: 83 per-notebook unique import occurrences across six notebooks, no missing names. This does not cover every nested import or constructor signature.
- Read classification acquisition implementation: qPredictiveEntropy uses marginal aggregation; qBALD constructs conditional joint label probabilities and integrates over posterior samples. Added conditional independence and exponential label-space scaling explanation to 27. Latest revision execution evidence pending.

### Phase 3 fidelity and calibration follow-up

- Revision `966ce1f`: 45 successful CI checks, zero failures.
- 30/31: validate probability simplex and finite entropy in multi-fidelity and mixed multi-fidelity examples, validate calibrated probabilities and finite decision risk, clarify disjoint synthetic calibration splits versus exchangeability and independent evaluation. 31 also checks upper continuous bound and finite mixed acquisition. Clarify highest current Bayes risk is a heuristic, not expected risk reduction. Latest execution pending.

### Phase 3 acceptance evidence

- Tested revision `9e09a02f57f525b08b8db419a0b61bee2c8480dc`: 45 successful checks, zero failures. Explicit notebook completion log entries: 26/31 job 160445119222; 28 job 160445118901; 29 job 160445118893; 30 job 160445118870; 27 job 160445118852.
- Source review of multiclass single-task fit and probability posterior confirms Adam minibatch variational training and shared seeded Sobol softmax moments; ordinal single-task probability posterior confirms analytic ordered-probit mean, quadrature variance and sample-based marginal intervals. Existing notebook explanations match these contracts.
- Accept Phase 3 within risk-based scope: all six individually revised and executed, public classification export names and selected learning/posterior/acquisition contracts checked. Not an exhaustive signature or numerical calibration audit of every extension. Ledger-only revision requires normal CI before merge.

### Phase 4 initial review

- Surveyed headings and optimization cells in all six notebooks. Added finite candidate/value and box-bound checks at 20 optimize_acqf call sites with explicit bounds; preserved optimizer choice and existing constraints. Standardized opening section heading and corrected 32 subsection hierarchy. Cleared saved outputs.
- Detailed API, mathematical semantics, narrative structure and fresh execution remain pending. All six are grouped in one PR.

### Phase 4 theory follow-up (32, 36, 37)

- Initial revision `c3d60d0`: 44 successful checks, one skipped, no failures; individual execution evidence not yet collected.
- Clarified analytic log improvement versus smoothed qLogEI, UCB beta, linear scalarization covariance and finite-MC differences, IID base samples versus joint posterior dependence. Updated stale prose and a heading. No optimizer or model code changed. Detailed source/API review and latest execution pending.

### Phase 4 theory follow-up (38, 39, 40)

- Revision `c6dc902`: 44 successful checks, one skipped, no failures.
- Clarified raw candidate batches versus restarts and retry counts; checked initial conditions. Added shape, finite and box checks for fixed and inter-point constrained candidates, preserving existing constraints. Replaced stale phase reference with notebook links. Clarified fantasy sample count and pending not guaranteeing uniqueness; checked EPIG candidate bounds. All six have received theory/prose revisions; source/API review and individual execution evidence remain pending.

### Phase 4 acceptance evidence

- Tested revision `a7756997a7b85ac13e31ab7fa9090cf3a96901e9`: 44 successful checks, zero failures, one skipped manual notebook job. Explicit completion logs: 32/36/40 job 160524869067; 37 job 160524869113; 38 job 160524869036; 39 job 160524869045.
- Selected source contracts reviewed: optim/dispatch.py backend routing and capability checks; optim/backends/botorch.py native delegation and constraint forwarding; acquisition/sampling/thompson.py MaxPosteriorSampling and replacement; acquisition/active_learning/epig.py pending buffer and conditional evaluation. No optimizer implementation changes required within this review.
- Accept six notebooks within risk-based audit scope; not exhaustive testing of every backend, signature or numerical property. Ledger-only revision requires normal CI before merge.

### Phase 5 initial review

- Surveyed headings and optimization cells in all five notebooks. Added finite candidate/value and box-bound checks at 16 call sites, explicit feasible-incumbent assertions in 41, and corrected duplicate section numbering in 42. Cleared saved outputs. Detailed theory/API, narrative and fresh execution pending.

### Phase 5 theory follow-up (33, 41, 42)

- Initial revision `83bdede`: 44 successful checks, zero failures, one skipped. Individual execution evidence pending.
- Clarified hypervolume geometry and scale, log smoothing, initial-model comparison and augmented Chebyshev scalarization; outcome constraint sign and smooth feasibility, feasible-incumbent assumption and safety limits; nonlinear equality residual and two-inequality transformation. Nine verified text replacements, no model/optimizer code changes. Detailed source/API review and latest execution pending.

### Phase 5 theory follow-up (43, 61)

- Clarified provisional incumbent fallback (retained heuristic, explicit diagnostic), independent-model weighting and batch feasibility approximation. Reorganized 61 into two numbered parts and added probability checks. All five theory/prose revisions recorded; detailed source/API and execution evidence pending.

### Phase 5 acceptance evidence

- Tested revision `1f167bc872e9c2449d7c7a121ba9f8a174b8fb83`: 44 successful checks, zero failures, one skipped manual job. Explicit notebook completion logs: 33/41/61 job 160564502125; 42 job 160564502109; 43 job 160564502415.
- Risk-based source review: classification_constraints.py probability product and objective weighting; composition.py constrained qEI/qEHVI builders; optim/constraints/contracts.py nonlinear equality expansion; optim/backends/botorch.py constraint forwarding. No exhaustive signature or numerical-property audit claimed. Provisional incumbent heuristic in 43 retained and documented, not a general feasibility-first strategy.
- Accept all five within the notebook audit scope. Ledger-only revision requires normal CI before merge.

### Phase 6 initial review

- Reviewed all 22 cells and BOCS/COMBO model and sequential strategy source contracts. Added quadratic feature and graph heat-kernel equations, enumeration limits and exhaustion behavior, candidate binary/unseen checks and sequential history/value checks. Corrected heading numbering and clarified that Hamming section visualizes distance rather than executing local search. No library implementation changes. Fresh notebook execution pending; risk-based source review, not exhaustive API coverage.

### Phase 7 initial review

- Surveyed headings and major code paths in all eight notebooks; modified 22 cells for candidate shape/finite/bounds checks, mixed legality, mask validity, probability validity, budget affordability and heading corrections. Detailed theory, source contracts and execution pending. Phase 6 PR #2260 merged before execution evidence was recorded; its ledger execution status remains pending until reconciled.

### Phase 7 theory follow-up (47–49)

- Initial revision `ea74765`: 46 successful checks, no failures. Individual execution evidence not yet reconciled.
- Reviewed turbo.py, objectives/risk.py and workflow/cost_budget.py for state threshold, geometry, risk aggregation and budget semantics. Corrected eight-iteration prose and heading sequence, added finite-scenario CVaR caveat, nominal observation assumption, MF-KG value equation and reservation/overspending distinction. Full public API review and latest execution pending.

### Phase 7 safety theory follow-up (50–51)

- Compared safety_bounds.py, safety.py, selection.py and expansion.py: upper/lower margins, observed seeds, finite pool screening and recheck, all-point batch acceptance, sum of marginal standard deviations. Clarified lack of joint probability and formal guarantees, finite-pool limitations, and moved trained GP heading before its example. Latest execution and full API review pending.

### Phase 7 decoupled theory follow-up (65–67)

- Reviewed acquisition/decoupled.py and optim/decoupled.py contracts for mask shape, normalized EPIG weights, unnormalized AL weights, finite decision KG, likelihood-weighted particles, signed cost ranking, budget restrictions and joint assignment limits. Added partial observation and fidelity distinctions, Brier cross-task caveat. Latest execution, partial observation helper source and final API checks pending.

### Phase 7 execution reconciliation

- Head `4edbe94dad165a5597c3b690354caa5839527b27`: 46 successful checks. Explicit execution completion: 47/66 job 160600724948; 48/67 job 160600724829; 65 job 160600724867; 49 job 160600724827; 51 job 160600724828. Seven execution rows updated; final API review remains pending.
- Phase 6 head `d9cfe3fa53bec29f28aa16b335e350cba21e116d`: 44 success, one skipped. Notebooks 50 and 53 are manual and were absent from CI targeted_manual allowlist. Added both to changed-manual CI and clarified 53 example scope to trigger its execution in this PR. Both execution statuses remain pending until explicit logs confirm success.
- Reviewed models/partial_observations.py: masked entries ignored, observed values finite, per-output order/dtype preserved, empty updates unchanged, known/unspecified variance mixing rejected.

### Phase 6–7 acceptance

- Head `da9b195caceb38ac8986c744f837f6715e573d53`: 48 successful checks, no failures or skips. Explicit execution completion for 53 (job 160605571146) and 50 (job 160605570999); other seven execution records above remain applicable because their notebooks were unchanged. CI now targets both changed manual notebooks.
- Checked Phase 7 robotorchan from-imports against package exports and concrete source definitions, including model, optimization, risk, safety, visualization, workflow, classification and decoupled benchmark APIs. Selected implementation contracts reviewed as documented above; risk-based source review, not exhaustive line-by-line library audit. No library implementation changes.
- All nine Phase 6–7 rows accepted; cumulative 49/144. This final ledger-only commit requires its own CI confirmation before merge.

### Phase 8 initial review

- Initial revisions across five notebooks: candidate shape/bounds/finite checks, AL section ordering and updated observation plot, EPIG noise variance wording, UQ and sensitivity analytic reference assertions, unused imports, section numbering and feasible candidate guard. Cleared stored outputs.
- Detailed API, theory (including BED sections 16–26 in notebook 35), source and individual execution checks pending. No library implementation changes.

### Phase 8 AL/BED theory follow-up

- Initial head `4dfda0ecd140e7b07cb4ae445c09ed364265ae6a`: 44 successful checks, one skipped, no failures; individual execution evidence pending.
- Notebooks 34 and 35: reviewed EPIG and Straddle source, selected Gaussian parameter design, particle information and Bayesian information implementation contracts. Added Gaussian EPIG formula, marginal/joint/conditional distinction, qNIPV assumptions, Straddle aggregation, Gaussian design covariance and loss definitions, EIG estimators and EVSI loss formulation. Detailed BED remaining contracts and final API checks pending; no acceptance status change yet.

### Phase 8 UQ and sensitivity follow-up

- Reviewed selected contracts in uq/propagation.py, reliability.py, active_learning.py and sensitivity/sobol.py, shapley.py, posterior.py. Added total variance, analytic moments and exceedance probability, Wilson interval scope, Sobol/DGSM definitions, correlated Gaussian Shapley interpretation, posterior path versus integration uncertainty, functional variance reduction and local risk linearization. Added Sobol analytic tolerance checks (absolute 0.08, finite-sample regression guard, not a general accuracy guarantee).
- Final API checks, remaining BED contracts and individual execution evidence pending. No library implementation changes.

### Phase 9 initial review

- Started notebooks 70–74: candidate shape, finite score and bounds checks where applicable; corrected additive versus product kernel explanation (70), component cross-covariance (71), filter versus smoother leakage caveat (74); cleared outputs. Notebook 72 initial inspection/serialization only, substantive review pending. Remaining 16 notebooks and detailed source/API/execution checks pending.
- Phase 8 PR #2262 merged with execution evidence for all five notebooks but final BED/heading review and ledger acceptance were not completed; retain pending acceptance rather than silently counting them complete.

### Phase 9 second initial-review batch

- Notebook 72 and 75–80: added gate covariance interpretation, ICM/LMC covariance formulas, replicate mean variance assumptions, dense versus state-space complexity caveat, elapsed-time forgetting and arrival-time caveat, aggregate forecast covariance, calibration leakage caveat. Added 11 candidate shape/finite-score guards across six notebooks; cleared outputs. Initial review only; detailed implementation/source and execution checks remain pending for all 11 notebooks 70–80. Remaining 81–90 not yet reviewed.

### Phase 9 third initial-review batch

- Prior head `5f290c2ae5bcaab3d14d828ac2837917b1c27848`: 44 successful checks, one skipped, no failures; individual notebook execution evidence not yet collected.
- Notebooks 81–90: clarified dynamic regret, pending conditional information, time-specific Pareto comparison, joint cost quantiles, prequential transfer weights, intervention versus conditioning, shared contextual decisions, binary enumeration complexity, mixed feasibility, and arrival-order versus evaluation-order region metrics. Markdown changes and cleared outputs only. All 21 notebooks have received initial review/revision; detailed code/API/theory and execution acceptance remains pending.

### Phase 9 foundational temporal theory follow-up

- Inspected selected source contracts in temporal/kernels.py, decomposition.py, regimes.py, autoregression.py, state_space.py and kalman.py. Added active time dimension, conditional component covariance, gated covariance, target-time split and arrival assumptions, and continuous-to-discrete state covariance equations in 70–74. Selected source review, not exhaustive; final API and individual execution checks remain pending. No library changes.

### Phase 9 advanced temporal theory follow-up

- Reviewed markdown and selected implementation contracts for 75–80: coregionalization, replicate handling, scalable inducing selection, streaming natural precision, recursive forecasting and rolling calibration. Clarified point-major indexing, total variance, mixed inducing constraints, prior-preserving forgetting, shared-function paths and resolved-label calibration. Selected source review only; final API and execution evidence pending.

### Phase 9 dynamic acquisition theory follow-up

- Reviewed selected contracts in acquisition/dynamic_lookahead.py, acquisition/temporal/information.py, acquisition/temporal/multiobjective.py, optim/temporal_output_fidelity.py and temporal/cost.py. Clarified finite reference KG, latent reference conditional information, model-dependent Pareto partition, and reservation max(expected cost, empirical quantile) in notebooks 81–84. API and individual execution acceptance pending.

### Phase 9 integrated temporal optimization theory follow-up

- Reviewed selected source contracts in optim/temporal_transfer.py, causal/temporal_proposal.py, acquisition/forecast.py, acquisition/temporal/robust.py, optim/temporal_mixed.py and optim/trust_region/dynamic_multi_search.py. Clarified transfer weights, same-time pending incremental gain, log-space scenario aggregation, robust utility versus risk objective, fixed-feature alternating search and region-level Thompson allocation in 85–90. All 21 notebooks have received selected theory/source review; API and individual execution acceptance remain pending.

### Phase 9 execution evidence

- Implementation head `c597a97c60fcb2da48e3e697b96bc228f6b53ca7`, workflow run 51974540544: 44 successful checks, one skipped manual job, zero failures. Explicit notebook completion logs: job 160697010373 (70,74,78,82,86,90); 160697010364 (73,77,81,85,89); 160697010346 (71,75,79,83,87); 160697010323 (72,76,80,84,88). All 21 passed. Normalized four malformed ledger rows (70,71,73,74) and reconciled their theory status with the foundational theory follow-up. Final public API and cross-notebook link/heading audit remains pending.

### Phase 9 foundational final review

- Notebooks 70–74: extracted 27 distinct module/symbol pairs across seven robotorchan modules; all names found in corresponding module source or package initializer. Successful execution corroborates import availability. Numbered level-two headings are sequential and relative parent-path Markdown link targets exist in repository tree. This is a risk-based review, not exhaustive API contract verification or anchor validation. Five rows accepted; 75–90 remain pending final review.

### Phase 9 advanced temporal final review

- Notebooks 75–80: 20 module paths and 110 distinct module/symbol pairs checked by name against corresponding source files or package initializers, corroborated by successful individual execution at c597a97. Numbered level-two headings sequential; relative parent-path Markdown link targets exist. Risk-based source review, not exhaustive API contract or anchor validation. Six rows accepted; 81–90 pending final review.

### Phase 9 dynamic BO and AL final review

- Notebooks 81–84: 25 module paths and 38 distinct module/symbol pairs checked by name against corresponding source files or package initializers, corroborated by individual execution at c597a97. Numbered level-two headings sequential; relative parent-path Markdown link targets exist. Risk-based review, not exhaustive API contract or anchor validation. Four rows accepted; 85–90 pending final review.

### Phase 9 integrated temporal final review and acceptance

- Notebooks 85–90: 26 module paths and 34 distinct module/symbol pairs checked by name against corresponding source files or package initializers, corroborated by individual execution at c597a97. Numbered level-two headings sequential; relative parent-path Markdown link targets exist. Risk-based review, not exhaustive API contract or anchor validation. All 21 Phase 9 rows now accepted. Phase 8 conditional acceptance remains outstanding and is not included in the formal count.

### Phase 10 physics GP review — [#2269](https://github.com/tanakakao/robotorchan/pull/2269)

Base a7d75ea. Each notebook passed in a fresh Python process with a fresh
ipykernel in-process kernel at 87b3c09. Notebook 98 passed again at 7b370f8
after switching the MC ranking to qLogEI to resolve the qEI numerics warning.
TCP and IPC socket binding were unavailable. No cells skipped or external data required.
Python 3.12.16, torch 2.8.0+cpu, BoTorch 0.18.1, GPyTorch 1.15.2,
ipykernel 7.4.0, nbformat 5.11.1. Reproduce from the repository root:

```bash
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
for path in examples/notebooks/*_physics_*.ipynb; do
  python - "$path" <<'PY' || exit 1
import sys, nbformat
from ipykernel.inprocess.manager import InProcessKernelManager
km = InProcessKernelManager()
km.start_kernel()
for cell in nbformat.read(sys.argv[1], 4).cells:
    if cell.cell_type == "code":
        km.kernel.shell.run_cell(cell.source, store_history=True).raise_error()
km.shutdown_kernel()
PY
done
```

| Notebook | Implementation and interpretation checked |
| --- | --- |
| 92 | PhysicsMean coordinate transforms and residual units |
| 93 | ModulatedResidualKernel weights on both arguments and extrapolation split |
| 94 | Double group average. Added reflection prediction check |
| 95 | Cross derivatives and value-only BO incumbent. Maximum derivative mismatch 1.33e-15 |
| 96 | Poisson sign and five-node quadrature target 5/32. Equality residual 0 |
| 97 | Hessian precision and separate plug-in BO model without slope uncertainty |
| 98 | FidelityBias gap, target-only incumbent and cost. Revised MC candidate 0.4286 |
| 99 | Quadratic discovery target versus shifted objective with sinusoidal residual |
| 100 | Restored section 1. Distinguished interpolated state from rate residuals |

Sequential section headings and runtime imports checked. Pipeline audit with
`--api-review` found no invalid Python cells across 144 notebooks.
Schema and local Markdown link checks passed (repository-wide missing cell ID warning).
`python -m pytest tests/physics -q` passed 241 tests with 32 warnings.
Notebook warnings included unstandardized physical outputs and Cholesky jitter.
Execution checks do not establish optimizer convergence, anchor validity or exhaustive API coverage.
Phase 8 remains pending.

### Phase 11 preference, transfer, causal and contextual BO — [#2271](https://github.com/tanakakao/robotorchan/pull/2271)

Base 59ea779. All 58 code cells passed in order at 91d6a3c.
Notebook 58 passed again in this ledger commit after switching scalar display
to `.item()` to remove a gradient conversion warning. Reproduce using the
Phase 10 environment and command above with the Bash loop header
`for path in examples/notebooks/{24,25,52,58,60}_*.ipynb; do`.
Each run started a fresh in-process kernel in a separate process.
Synthetic data only, no skipped cells.

| Notebook | Cells passed | Review and numerical checks |
| --- | ---: | --- |
| 24 | 13 | PairwiseGP posterior, EUBO with and without a previous winner. Checked centered pointwise variance against the full covariance projection. |
| 25 | 7 | Corrected the initial winner from item 2 to item 3. Checked all seven comparisons against feedback and removed category truncation. Reviewed the pair loop index offset. |
| 52 | 11 | Distinguished warm start from TAF history, seeded torch and checked nonnegative normalized RGPE weights. Source-free mixed example demonstrates the API only. |
| 58 | 20 | Checked intervention-only incumbent, MC sample axis and convexity bound on EI against the GP-SCM proposal implementation. |
| 60 | 7 | Verified exact values 0.94 and 1 and invariance to weight scaling. Reviewed separate q=1 searches in ask_contexts. |

Added missing cell IDs in 25, 52 and 58. Numbered sections are consecutive
(52 starts at 0). All 26 distinct from-import pairs across 14 modules ran.
Schema, local Markdown links and pipeline Python parsing passed across 144 notebooks.
Targeted pytest run passed 59 tests with 18 warnings:

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m pytest -q \
  tests/causal/test_gp_scm{,_study}.py tests/models/preference \
  tests/optim/test_contextual_policy.py tests/optim/transfer/test_rgpe*.py \
  tests/acquisition/test_preference_mixed_batch_loop.py
```

Remaining warnings include Cholesky jitter (24), internal EI/qEI numerical
warnings and random initial conditions (52), and input scaling (58).
These examples check API usage and numerical identities. Candidate stability,
causal identification and anchor validity are outside these checks.
Phase 8 remains pending.

### Phase 12 factories and workflows — [#2281](https://github.com/tanakakao/robotorchan/pull/2281)

Base 02e60ad, examples e21ad2a. All 104 code cells passed in order in
separate processes using the Phase 10 in-process kernel procedure with
`for path in examples/notebooks/{44,45,46,62,63,68,91}_*.ipynb; do`.
Same Phase 10 versions, plus cmaes 0.13.1. Synthetic examples, no external data.

| Notebook | Passed cells | Findings and checks |
| --- | ---: | --- |
| 44 | 9 | Matched the five logged values and incumbents to rows 8–12 and the cumulative maximum over all observations. |
| 45 | 11 | Verified 13 completed observations and the unpruned incremental qLogNEI baseline including one pending point. |
| 46 | 20 | Checked reverse-order tell by trial number and clarified initial sampling versus model-based batches. |
| 62 | 26 | Compared posterior mean and variance after loading identical state into a directly constructed GP. |
| 63 | 21 | Restricted the improvement baseline to feasible observations and guarded the empty set. Distinguished recommendation filtering from direct construction. |
| 68 | 7 | Verified missing conductivity stays absent after partial tell and the first observation survives completion. |
| 91 | 10 | Checked available input and response rows against arrival times. Corrected section hierarchy and ordering. |

62 and 63 use qLogEI for the forest and validate REMBO bounds and finite scores.
63 reports the nonstationary GP combination as incompatible because the registry
requires posterior sampling support, so that branch is skipped there. 62 runs
the direct example. This discrepancy remains open for registry review.
Warnings included scaling, forest tensor conversion, jitter and fallback to
symmetric eigendecomposition. Execution does not establish numerical convergence.

Reviewed sequential headings and 54 distinct from-import pairs across 23 modules.
Schema, local Markdown links and pipeline parsing passed for 144 notebooks.
Targeted tests passed (210 tests, 19 warnings):

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m pytest -q \
  tests/study/test_{ask_tell,batch_mixed,decoupled}.py \
  tests/temporal/test_temporal_factory.py tests/workflow/test_recommendation.py \
  tests/models/contracts/test_model_factory.py tests/acquisition/test_acquisition_factory.py \
  tests/optim/contracts/test_{optimizer,search_strategy}_factory.py
```

Phase 8 remains pending. Phase 13 is cross-cutting and adds no inventory rows.
