"""Jupyter Notebook の実行確認用スクリプト。

通常の CI では比較的軽量な Notebook のみ実行し、Fully Bayesian SAAS や
構造化出力のように実行時間が長くなりやすい Notebook は除外する。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOK_DIR = Path(__file__).resolve().parent / "notebooks"
CASE_STUDY_DIR = NOTEBOOK_DIR / "case_studies"
BENCHMARK_NOTEBOOK_DIR = NOTEBOOK_DIR.parents[1] / "benchmarks" / "notebooks"
RETIRED_NOTEBOOK_NUMBERS = {54, 55, 56, 57, 59, 64, 69}

DEFAULT_NOTEBOOKS = [
    "01_single_task_gp.ipynb",
    "02_mixed_single_task_gp.ipynb",
    "03_multi_fidelity_gp.ipynb",
    "04_multitask_gp.ipynb",
    "05_model_list_gp.ipynb",
    "06_variational_gp.ipynb",
    "08_map_saas_and_additive_gp.ipynb",
    "10_hierarchical_gp.ipynb",
    "11_heterogeneous_multitask_gp.ipynb",
    "12_contextual_gp.ipynb",
    "13_robust_gp.ipynb",
    "14_robust_observation_models.ipynb",
    "15_noise_models.ipynb",
    "16_uncertain_input_gp.ipynb",
    "17_nonstationary_gp.ipynb",
    "18_reduced_gp.ipynb",
    "19_neural_reduction_gp.ipynb",
    "20_reduced_multitask_gp.ipynb",
    "21_mixed_reduced_gp.ipynb",
    "24_pairwise_gp.ipynb",
    "26_classification_active_learning.ipynb",
    "28_classification_robust_uncertain.ipynb",
    "29_classification_probability_layers.ipynb",
    "30_multiclass_classification_active_learning.ipynb",
    "31_ordinal_classification_active_learning.ipynb",
    "32_standard_acquisition.ipynb",
    "33_multiobjective_acquisition.ipynb",
    "34_active_learning_acquisition.ipynb",
    "35_regression_active_learning.ipynb",
    "36_objective_posterior_transform.ipynb",
    "37_posterior_sampling.ipynb",
    "38_acquisition_initialization.ipynb",
    "39_acquisition_optimization.ipynb",
    "40_batch_async_fantasization.ipynb",
    "41_outcome_constrained_bo.ipynb",
    "42_nonlinear_candidate_constraints.ipynb",
    "43_heterogeneous_constrained_bo.ipynb",
    "44_sequential_bo_workflow.ipynb",
    "45_end_to_end_workflows.ipynb",
    "47_turbo_trust_region.ipynb",
    "48_robust_input_perturbation.ipynb",
    "58_causal_bayesian_optimization.ipynb",
    "61_heterogeneous_classification_constraints.ipynb",
    "62_unified_factories.ipynb",
    "63_capability_recommendation.ipynb",
    "unified_study.ipynb",
    "65_decoupled_bo_basics.ipynb",
    "66_decoupled_cost_mixed_multifidelity.ipynb",
    "67_decoupled_heterogeneous_classification.ipynb",
    "68_decoupled_study_async.ipynb",
    "decoupled_bo.ipynb",
    "70_temporal_gp.ipynb",
    "71_additive_temporal_gp.ipynb",
    "72_temporal_regimes.ipynb",
    "73_gp_narx.ipynb",
    "74_state_space_gp.ipynb",
    "75_multioutput_spatiotemporal_gp.ipynb",
    "76_robust_temporal_gp.ipynb",
    "77_scalable_temporal_gp.ipynb",
    "78_online_temporal_gp.ipynb",
    "79_temporal_forecasting.ipynb",
    "80_temporal_classification.ipynb",
    "81_dynamic_bo.ipynb",
    "82_temporal_active_learning.ipynb",
    "83_dynamic_multiobjective.ipynb",
    "84_temporal_heterogeneous_decoupled.ipynb",
    "85_temporal_transfer_bo.ipynb",
    "86_temporal_causal_bo.ipynb",
    "87_temporal_contextual_bo_al.ipynb",
    "88_temporal_combinatorial_bo_al.ipynb",
    "89_temporal_mixed_bo_al.ipynb",
    "90_dynamic_multi_region_bo.ipynb",
    "91_temporal_factory.ipynb",
    "92_physics_informed_foundation.ipynb",
    "93_physics_discrepancy.ipynb",
    "94_physics_kernels.ipynb",
    "95_physics_derivatives.ipynb",
    "96_physics_operators.ipynb",
    "97_physics_calibration.ipynb",
    "98_physics_multifidelity.ipynb",
    "99_physics_symbolic.ipynb",
    "100_physics_temporal.ipynb",
    "101_uncertainty_quantification.ipynb",
    "102_sensitivity_analysis.ipynb",
    "103_uq_active_learning_robust_bo.ipynb",
    "104_functional_data.ipynb",
    "105_functional_input.ipynb",
    "106_functional_output.ipynb",
    "107_functional_paired.ipynb",
    "108_functional_target_bo.ipynb",
    "109_functional_profile_bo.ipynb",
    "110_functional_active_learning.ipynb",
    "111_functional_risk.ipynb",
    "112_functional_fidelity.ipynb",
    "113_functional_workflow.ipynb",
    "114_inverse_gaussian.ipynb",
    "115_inverse_active.ipynb",
    "116_inverse_sbi.ipynb",
    "cross_library_comparison.ipynb",
    "concrete_strength_optimization.ipynb",
    "superconductor_composition.ipynb",
    "titanium_multiobjective.ipynb",
    "superconductor_high_dimensional.ipynb",
    "concrete_slump_constrained.ipynb",
    "concrete_binary_quality.ipynb",
    "concrete_process_window.ipynb",
    "building_energy_optimization.ipynb",
    "airfoil_noise_optimization.ipynb",
    "yacht_resistance_optimization.ipynb",
    "steel_defect_multiclass.ipynb",
    "wine_quality_ordinal.ipynb",
    "rice_variety_binary.ipynb",
    "titanium_decoupled_measurement.ipynb",
    "yacht_speed_robust_optimization.ipynb",
    "corn_nir_moisture_active_learning.ipynb",
    "corn_nir_band_selection.ipynb",
    "materials_project_dielectric_screening.ipynb",
    "p3ht_cnt_conductivity_optimization.ipynb",
    "fegapd_xrd_peak_boundary.ipynb",
    "dielectric_ceramic_experiment_design.ipynb",
    "lpbf_titanium_process_transfer.ipynb",
    "htem_thin_film_process_multiobjective.ipynb",
    "lpbf_optical_regime_active_learning.ipynb",
    "nasa_milling_wear_temporal_learning.ipynb",
    "wbm_oxide_cost_aware_screening.ipynb",
    "jarvis_band_gap_multi_fidelity.ipynb",
]

SLOW_NOTEBOOKS = [
    "07_saas_gp.ipynb",
    "09_structured_output_gp.ipynb",
]

EXCLUDED_NOTEBOOKS = [
    "air_quality_forecasting.ipynb",
    "household_power_forecasting.ipynb",
    "household_power_decomposition.ipynb",
    "beijing_multioutput_forecast.ipynb",
    "beijing_sensor_gap_reconstruction.ipynb",
    "power_scalable_gp.ipynb",
    "power_online_gp.ipynb",
    "air_quality_narx.ipynb",
    "air_quality_future_classification.ipynb",
    "hydraulic_condition_estimation.ipynb",
    "beijing_spatiotemporal_gp.ipynb",
    "air_quality_temporal_al.ipynb",
    "air_quality_decoupled_temporal_al.ipynb",
    "22_expressive_surrogate_gp.ipynb",
    "23_non_gp_surrogates.ipynb",
    "25_mixed_preference_bo.ipynb",
    "27_binary_classification_extensions.ipynb",
    "46_study_ask_tell_mixed_q_batch.ipynb",
    "49_multifidelity_cost_aware.ipynb",
    "50_safe_bo_usage_guide.ipynb",
    "51_safe_bo_mixed_q_batch.ipynb",
    "52_transfer_bayesian_optimization.ipynb",
    "53_combinatorial_bayesian_optimization.ipynb",
    "high_dimensional_bo.ipynb",
    "heterogeneous_bo.ipynb",
    "turbo_multi.ipynb",
    "safe_bo.ipynb",
    "causal_bo.ipynb",
    "60_contextual_bayesian_optimization.ipynb",
]


def validate_notebook_manifest() -> dict[str, Path]:
    """実行区分が正しいNotebookのファイル名とパスを返す。"""
    paths = {}
    for path in sorted([*NOTEBOOK_DIR.rglob("*.ipynb"), *BENCHMARK_NOTEBOOK_DIR.rglob("*.ipynb")]):
        if path.name in paths:
            raise ValueError(f"Notebook のファイル名が重複しています: {paths[path.name]}, {path}")
        paths[path.name] = path
    discovered = set(paths)
    prefixes = [name.split("_", 1)[0] for name in discovered if name.split("_", 1)[0].isdecimal()]
    expected = [
        f"{number:02d}"
        for number in range(1, len(prefixes) + len(RETIRED_NOTEBOOK_NUMBERS) + 1)
        if number not in RETIRED_NOTEBOOK_NUMBERS
    ]
    if sorted(prefixes, key=int) != expected:
        raise ValueError("Notebook の番号は 01 から重複・欠番なく連続させてください。")
    groups = {
        "default": set(DEFAULT_NOTEBOOKS),
        "slow": set(SLOW_NOTEBOOKS),
        "excluded": set(EXCLUDED_NOTEBOOKS),
    }

    duplicates = (
        (groups["default"] & groups["slow"])
        | (groups["default"] & groups["excluded"])
        | (groups["slow"] & groups["excluded"])
    )
    if duplicates:
        raise ValueError(f"Notebook の実行区分が重複しています: {sorted(duplicates)}")

    declared = set().union(*groups.values())
    ci_group_by_name = {name: group_name for group_name, names in groups.items() for name in names}
    metadata_group = {"default": "default", "slow": "slow", "manual": "excluded"}
    for name in sorted(discovered):
        notebook = nbformat.read(paths[name], as_version=4)
        metadata = notebook.metadata.get("robotorchan")
        if metadata is None or "ci" not in metadata:
            continue
        declared_ci = metadata["ci"]
        if declared_ci not in metadata_group:
            raise ValueError(f"Notebook metadata ci が不正です: {name}: {declared_ci!r}")
        expected_group = metadata_group[declared_ci]
        actual_group = ci_group_by_name.get(name)
        if actual_group != expected_group:
            raise ValueError(
                "Notebook metadata ci と manifest の実行区分が一致しません: "
                f"{name}: metadata={declared_ci!r}, manifest={actual_group!r}"
            )

    undeclared = discovered - declared
    missing = declared - discovered
    if undeclared or missing:
        raise ValueError(
            "Notebook manifest が実ファイルと一致しません: "
            f"undeclared={sorted(undeclared)}, missing={sorted(missing)}"
        )
    return paths


def execute_notebook(path: Path, timeout: int) -> None:
    """Notebook を上から順に実行し、例外があればそのまま失敗させる。"""
    print(f"[notebook] 実行開始: {path.name}", flush=True)
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
    print(f"[notebook] 実行完了: {path.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="robotorchan Notebook を実行確認します。")
    parser.add_argument(
        "--include-slow",
        action="store_true",
        help="通常 CI では除外する重い Notebook も実行します。",
    )
    parser.add_argument(
        "--include-excluded",
        action="store_true",
        help="通常 CI 対象外の Notebook も実行します。",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="1セルあたりのタイムアウト秒数。既定値は 300 秒です。",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--case-studies",
        action="store_true",
        help="実データ応用事例の Notebook をすべて実行します。",
    )
    selection.add_argument(
        "--only",
        action="append",
        choices=DEFAULT_NOTEBOOKS + SLOW_NOTEBOOKS + EXCLUDED_NOTEBOOKS,
        help="指定したNotebookのみ実行します。複数回指定できます。",
    )
    parser.add_argument("--shard-index", type=int, default=0, help="Zero-based shard index.")
    parser.add_argument("--shard-count", type=int, default=1, help="Total number of shards.")
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("Require 0 <= --shard-index < --shard-count.")

    paths = validate_notebook_manifest()

    notebook_names = list(DEFAULT_NOTEBOOKS)
    if args.include_slow:
        notebook_names.extend(SLOW_NOTEBOOKS)
    if args.include_excluded:
        notebook_names.extend(EXCLUDED_NOTEBOOKS)
    if args.only:
        notebook_names = list(dict.fromkeys(args.only))
    if args.case_studies:
        notebook_names = [
            name for name, path in paths.items() if path.is_relative_to(CASE_STUDY_DIR)
        ]
        if not notebook_names:
            parser.error("実データ応用事例の Notebook が見つかりません。")

    notebook_names = notebook_names[args.shard_index :: args.shard_count]
    if not notebook_names:
        parser.error("The selected notebook shard is empty.")
    for name in notebook_names:
        execute_notebook(paths[name], timeout=args.timeout)

    print(f"[notebook] {len(notebook_names)} 本の実行確認が完了しました。", flush=True)


if __name__ == "__main__":
    main()
