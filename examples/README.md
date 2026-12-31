# robotorchan examples

このディレクトリには `robotorchan.models` の代表的なモデルファミリーと利用パターンの実行可能な使用例を収録します。すべての public class に1対1で Notebook を作るのではなく、同じ理論・学習契約を共有する派生モデルは概念単位でまとめます。

中心となるサンプルは `examples/notebooks/` 以下の Jupyter Notebook です。モデルの選び方は [`docs/models.md`](../docs/models.md)、具体的な使い方は本ディレクトリ、実装の正しさは `tests/` を参照してください。

ドキュメント全体では、[プロジェクトREADME](../README.md) → [Getting Started](../docs/README.md) →
[モデル選択](../docs/getting_started/model_selection.md) → [Model guides](../docs/models/README.md) →
[理論確認](../docs/theory/README.md) → **実行例（現在地）**、という導線を想定しています。モデルの背景を確認したい場合は対応する理論章へ戻り、実装詳細が必要な場合は [architecture](../docs-internal/architecture/architecture.md) を参照してください。

[ベンチマークNotebook一覧](notebooks/benchmarks/README.md)から、個別の手法比較と、保存結果を再集計するライブラリ横断比較を開けます。

[実データ応用事例](notebooks/case_studies/README.md)では、公開データからモデルを学習し、
次の実験候補の提案と逐次探索を実行したうえで、保存済みの比較結果を読み解きます。

[誘電体セラミックスの研究計画](notebooks/research_workflows/dielectric_ceramic_experiment_design.ipynb)では、
組成と焼成条件を同時に設計し、温度別の測定CSVからStudyを復元して次の試作を選びます。

## インストール

Notebook 用依存関係を含めてインストールします。

```bash
pip install -e ".[examples,dataframe]"
```

Fully Bayesian SAAS の例も実行する場合は次を使用します。

```bash
pip install -e ".[examples,dataframe,fully-bayesian]"
```

## 単体実行できるPython例

[`unified_api_workflow.py`](unified_api_workflow.py) では、2出力Exact GPのfit、
BoTorch標準Sampler / Objective / qSimpleRegretとrobotorchanのSobol Optimizerを接続します。

```bash
python examples/unified_api_workflow.py
```

契約の詳細は [Unified API workflow](../docs/optimization/unified-api-workflow.md) にまとめています。

## ベンチマークとの使い分け

モデル・獲得関数の学習例は以下の Notebook を参照してください。複数 seed の公平な実測比較や保存済み結果の再生成には [Benchmark Quickstart](../docs/benchmarks/quickstart.md) を使用します。Notebook の1回の実行結果だけでは性能の優位性を判断できません。

## Notebook の方針

Notebook の標準構成・metadata・Tier A/B/C の要件は、
[`notebook-authoring-standard.md`](../docs-internal/maintenance/notebook-authoring-standard.md) を
source of truth とします。CI の default / slow / specialist 実行方針は
[`notebook-ci.md`](../docs-internal/maintenance/notebook-ci.md) を参照してください。

各 Notebook は単体で理解でき、上から順番に実行できる構成にします。説明文と見出しは原則として日本語とし、モデル名・API名・Bayesian Optimization / posterior / likelihood など、コードと対応付けた方が分かりやすい技術用語は英語表記を残します。

基本構成は次のとおりです。

1. このモデルを使う場面
2. Import と再現性設定
3. 合成データ
4. モデル構築
5. robotorchan 共通 API
6. モデル学習
7. Posterior 予測
8. 可視化
9. Bayesian Optimization の例（適用できる場合）
10. 使い所と注意点

### 共通 API

supervised wrapper では、対応している場合に次の robotorchan 共通 API を確認します。

```python
model.raw_train_X
model.raw_train_Y
model.raw_train_Yvar
model.raw_data
model.raw_data_names
model.supports_mll
model.make_mll()
```

特殊なモデルでは、無理に supervised API に合わせず、そのモデル固有の raw-data interface を示します。例えば `PairwiseGP` は pairwise comparison を扱い、Fully Bayesian SAAS は exact-MML の `make_mll()` を意図的に提供しません。

一般的なモデル・獲得関数は直接生成し、Factoryは動的な手法選択や比較に使います。
混合変数の直接指定・探索空間の再利用は [Notebook 02](notebooks/02_mixed_single_task_gp.ipynb)、
制約の直接指定・再利用は [Notebook 39](notebooks/39_acquisition_optimization.ipynb) を参照してください。

## データ

実データがモデル理解に不可欠でない限り、小さな合成データを使用します。これにより再現性、実行速度、ネットワーク非依存性、理解しやすさ、将来の CI 実行可能性を保ちます。

主要なロジックを隠す共通 helper module は避け、多少の重複であれば Notebook 内に小さな関数を定義します。

## 可視化

共通の可視化 API は Matplotlib（既定）と Plotly の optional backend を提供します。Notebook の既定の描画依存は Matplotlib です。[可視化API](../docs/guide/visualization.md) と [Notebook 01](notebooks/01_single_task_gp.ipynb) で共通描画関数とレポート向け再描画を確認できます。通常の回帰例では、可能な範囲で学習観測値、posterior mean、不確実性、BO の候補点を可視化します。

学習済みモデルから断面グリッドと観測点を取得し、候補点を重ねる例は
[Notebook 01](notebooks/01_single_task_gp.ipynb)、[02](notebooks/02_mixed_single_task_gp.ipynb)、
[05](notebooks/05_model_list_gp.ipynb)、[32](notebooks/32_standard_acquisition.ipynb) を参照してください。

## 現在の coverage

Notebook は標準・高次元・ロバスト・混合GP、分類・非GP、獲得関数と探索戦略、ベイズ実験計画、時系列・Physics-informed GP、UQ・感度分析を概念単位でカバーします。1 public class = 1 Notebook にはせず、同じ統計的仮定や学習契約を共有するモデルは同じ Notebook で比較します。

## Notebook 一覧

番号付きNotebookは理論の基礎からモデル構築、獲得関数、最適化、時系列・物理知識の応用へ進む学習経路です。既存番号は参照の安定性のため維持し、ベンチマークへ移動した番号は再利用しません。CIの実行順・実行区分は `run_notebooks.py` で管理します。

### GPの基礎

| Notebook | 主なモデル | 状態 |
|---|---|---|
| [`01_single_task_gp.ipynb`](notebooks/01_single_task_gp.ipynb) | `SingleTaskGP` | 利用可能 |
| [`02_mixed_single_task_gp.ipynb`](notebooks/02_mixed_single_task_gp.ipynb) | `MixedSingleTaskGP` | 利用可能 |
| [`03_multi_fidelity_gp.ipynb`](notebooks/03_multi_fidelity_gp.ipynb) | `SingleTaskMultiFidelityGP` | 利用可能 |
| [`04_multitask_gp.ipynb`](notebooks/04_multitask_gp.ipynb) | `MultiTaskGP`, `KroneckerMultiTaskGP` | 利用可能 |
| [`05_model_list_gp.ipynb`](notebooks/05_model_list_gp.ipynb) | `ModelListGP` | 利用可能 |
| [`06_variational_gp.ipynb`](notebooks/06_variational_gp.ipynb) | `SingleTaskVariationalGP` | 利用可能 |

### 発展的なGPモデル

| Notebook | 主なモデル | 状態 |
|---|---|---|
| [`07_saas_gp.ipynb`](notebooks/07_saas_gp.ipynb) | `SaasFullyBayesianSingleTaskGP`, `SaasFullyBayesianMultiTaskGP` | 利用可能 / 通常CI対象外 |
| [`08_map_saas_and_additive_gp.ipynb`](notebooks/08_map_saas_and_additive_gp.ipynb) | `AdditiveMapSaasSingleTaskGP`, `EnsembleMapSaasSingleTaskGP`, `OrthogonalAdditiveGP` | 利用可能 |
| [`09_structured_output_gp.ipynb`](notebooks/09_structured_output_gp.ipynb) | `HigherOrderGP`, `LatentKroneckerGP` | 利用可能 / 通常CI対象外 |
| [`10_hierarchical_gp.ipynb`](notebooks/10_hierarchical_gp.ipynb) | `HierarchicalConditionalKernelGP`, `HierarchicalConditionalKernelMultiTaskGP` | 利用可能 |
| [`11_heterogeneous_multitask_gp.ipynb`](notebooks/11_heterogeneous_multitask_gp.ipynb) | `HeterogeneousMTGP` | 利用可能 |
| [`12_contextual_gp.ipynb`](notebooks/12_contextual_gp.ipynb) | `SACGP`, `LCEAGP`, `LCEMGP` | 利用可能 |
| [`13_robust_gp.ipynb`](notebooks/13_robust_gp.ipynb) | `RobustRelevancePursuitSingleTaskGP` | 利用可能 |
| [`14_robust_observation_models.ipynb`](notebooks/14_robust_observation_models.ipynb) | Student-t, Contaminated | 利用可能 |
| [`15_noise_models.ipynb`](notebooks/15_noise_models.ipynb) | Replicate Noise | 利用可能 |
| [`16_uncertain_input_gp.ipynb`](notebooks/16_uncertain_input_gp.ipynb) | Uncertain Input / Categorical | 利用可能 |
| [`17_nonstationary_gp.ipynb`](notebooks/17_nonstationary_gp.ipynb) | Nonstationary GP | 利用可能 |

### 次元削減・表現力の高いモデル

| Notebook | 主なモデル | 状態 |
|---|---|---|
| [`18_reduced_gp.ipynb`](notebooks/18_reduced_gp.ipynb) | PCA / PLS / Random Projection | 利用可能 |
| [`19_neural_reduction_gp.ipynb`](notebooks/19_neural_reduction_gp.ipynb) | AE / VAE / Supervised AE | 利用可能 |
| [`20_reduced_multitask_gp.ipynb`](notebooks/20_reduced_multitask_gp.ipynb) | Reduced MultiTask | 利用可能 |
| [`21_mixed_reduced_gp.ipynb`](notebooks/21_mixed_reduced_gp.ipynb) | Mixed PCA / PLS | 利用可能 |
| [`22_expressive_surrogate_gp.ipynb`](notebooks/22_expressive_surrogate_gp.ipynb) | DKL / I-BNN / Spectral Mixture / DeepGP | 利用可能 / 解説中心 |
| [`23_non_gp_surrogates.ipynb`](notebooks/23_non_gp_surrogates.ipynb) | Random Forest / Extra Trees / Gradient Boosting / NGBoost | 利用可能 / 通常CI対象外 |

### 選好学習

| Notebook | 主なモデル | 状態 |
|---|---|---|
| [`24_pairwise_gp.ipynb`](notebooks/24_pairwise_gp.ipynb) | `PairwiseGP` | 利用可能 |
| [`25_mixed_preference_bo.ipynb`](notebooks/25_mixed_preference_bo.ipynb) | Mixed Preference BO | 利用可能 / 通常CI対象外 |

### 分類・分類Active Learning

| Notebook | 主なモデル | 状態 |
|---|---|---|
| [`26_classification_active_learning.ipynb`](notebooks/26_classification_active_learning.ipynb) | Binary GP Classification / AL | 利用可能 |
| [`27_binary_classification_extensions.ipynb`](notebooks/27_binary_classification_extensions.ipynb) | 拡張Binary GP / Mixed / q-batch Active Learning | 利用可能 / 通常CI対象外 |
| [`28_classification_robust_uncertain.ipynb`](notebooks/28_classification_robust_uncertain.ipynb) | Robust / Uncertain-input Classification | 利用可能 |
| [`29_classification_probability_layers.ipynb`](notebooks/29_classification_probability_layers.ipynb) | Ensemble / Calibration / Reliability / Conformal | 利用可能 |
| [`30_multiclass_classification_active_learning.ipynb`](notebooks/30_multiclass_classification_active_learning.ipynb) | Multiclass GP分類 / Active Learning | 利用可能 |
| [`31_ordinal_classification_active_learning.ipynb`](notebooks/31_ordinal_classification_active_learning.ipynb) | 順序GP分類 / Mixed / q-batch / Ask-and-Tell | 利用可能 |

### 獲得関数・Posterior・Sampling

| Notebook | 主なモデル | 状態 |
|---|---|---|
| [`32_standard_acquisition.ipynb`](notebooks/32_standard_acquisition.ipynb) | Standard BO acquisition | 利用可能 |
| [`33_multiobjective_acquisition.ipynb`](notebooks/33_multiobjective_acquisition.ipynb) | Multi-objective acquisition | 利用可能 |
| [`34_active_learning_acquisition.ipynb`](notebooks/34_active_learning_acquisition.ipynb) | Regression Active Learning | 利用可能 |
| [`35_regression_active_learning.ipynb`](notebooks/35_regression_active_learning.ipynb) | Regression Active Learning / Bayesian experimental design | 利用可能 |
| [`36_objective_posterior_transform.ipynb`](notebooks/36_objective_posterior_transform.ipynb) | Objective / PosteriorTransform | 利用可能 |
| [`37_posterior_sampling.ipynb`](notebooks/37_posterior_sampling.ipynb) | Posterior / Sampling | 利用可能 |

### 候補最適化・制約

| Notebook | 主なモデル | 状態 |
|---|---|---|
| [`38_acquisition_initialization.ipynb`](notebooks/38_acquisition_initialization.ipynb) | Acquisition Initialization | 利用可能 |
| [`39_acquisition_optimization.ipynb`](notebooks/39_acquisition_optimization.ipynb) | Acquisition Optimization | 利用可能 |
| [`40_batch_async_fantasization.ipynb`](notebooks/40_batch_async_fantasization.ipynb) | Batch / Async / Fantasization | 利用可能 |
| [`41_outcome_constrained_bo.ipynb`](notebooks/41_outcome_constrained_bo.ipynb) | Outcome-constrained BO | 利用可能 |
| [`42_nonlinear_candidate_constraints.ipynb`](notebooks/42_nonlinear_candidate_constraints.ipynb) | Nonlinear candidate constraints | 利用可能 |
| [`43_heterogeneous_constrained_bo.ipynb`](notebooks/43_heterogeneous_constrained_bo.ipynb) | Heterogeneous constrained BO | 利用可能 |

### BO実行フロー・Study

| Notebook | 主なモデル | 状態 |
|---|---|---|
| [`44_sequential_bo_workflow.ipynb`](notebooks/44_sequential_bo_workflow.ipynb) | Sequential BO workflow | 利用可能 |
| [`45_end_to_end_workflows.ipynb`](notebooks/45_end_to_end_workflows.ipynb) | Sequential / Batch / Async E2E | 利用可能 |
| [`46_study_ask_tell_mixed_q_batch.ipynb`](notebooks/46_study_ask_tell_mixed_q_batch.ipynb) | Study / Ask-and-Tell | 利用可能 / 通常CI対象外 |

### 高度なBayesian Optimization

| Notebook | 主なモデル | 状態 |
|---|---|---|
| [`47_turbo_trust_region.ipynb`](notebooks/47_turbo_trust_region.ipynb) | TuRBO / Trust Region | 利用可能 |
| [`48_robust_input_perturbation.ipynb`](notebooks/48_robust_input_perturbation.ipynb) | Robust BO / Input Perturbation | 利用可能 |
| [`49_multifidelity_cost_aware.ipynb`](notebooks/49_multifidelity_cost_aware.ipynb) | Multi-Fidelity / Cost-aware BO | 利用可能 / 通常CI対象外 |
| [`50_safe_bo_usage_guide.ipynb`](notebooks/50_safe_bo_usage_guide.ipynb) | Safe BO 日本語利用ガイド | 利用可能 / 通常CI対象外 |
| [`51_safe_bo_mixed_q_batch.ipynb`](notebooks/51_safe_bo_mixed_q_batch.ipynb) | Safe BO Mixed / q-batch | 利用可能 / 通常CI対象外 |
| [`52_transfer_bayesian_optimization.ipynb`](notebooks/52_transfer_bayesian_optimization.ipynb) | Transfer BO | 利用可能 / 通常CI対象外 |
| [`53_combinatorial_bayesian_optimization.ipynb`](notebooks/53_combinatorial_bayesian_optimization.ipynb) | Combinatorial BO | 利用可能 / 通常CI対象外 |

### 因果ベイズ最適化

| Notebook | 主な機能 | 状態 |
|---|---|---|
| [`58_causal_bayesian_optimization.ipynb`](notebooks/58_causal_bayesian_optimization.ipynb) | 既知DAG、do介入、GP、LogEI、Ask-and-Tell | 利用可能 |

### 文脈付きBO・異種出力制約

| Notebook | 主な機能 | 状態 |
|---|---|---|
| [`60_contextual_bayesian_optimization.ipynb`](notebooks/60_contextual_bayesian_optimization.ipynb) | 操作変数と観測Context、Ask-and-Tell、方策評価 | 利用可能 / 通常CI対象外 |
| [`61_heterogeneous_classification_constraints.ipynb`](notebooks/61_heterogeneous_classification_constraints.ipynb) | 単目的・多目的回帰と多クラス・順序分類制約 | 利用可能 |

### ベンチマーク

| Notebook | 主なモデル | 状態 |
|---|---|---|
| [`high_dimensional_bo.ipynb`](../benchmarks/notebooks/high_dimensional_bo.ipynb) | 高次元BO benchmark | 利用可能 / benchmark解説 |
| [`heterogeneous_bo.ipynb`](../benchmarks/notebooks/heterogeneous_bo.ipynb) | Heterogeneous BO benchmark | 利用可能 / 通常CI対象外 |
| [`turbo_multi.ipynb`](../benchmarks/notebooks/turbo_multi.ipynb) | TuRBO-m benchmark | 利用可能 / 通常CI対象外 |
| [`safe_bo.ipynb`](../benchmarks/notebooks/safe_bo.ipynb) | Safe BO benchmark | 利用可能 / 通常CI対象外 |
| [`causal_bo.ipynb`](../benchmarks/notebooks/causal_bo.ipynb) | Causal BO / 固定集合GP-BO / Randomの比較 | 利用可能 / 手動実行 |


## Benchmark

再現可能な性能比較・探索戦略比較は `benchmarks/` に配置します。Notebook は利用方法や結果の読み方を説明する役割とし、benchmark本体のロジックをNotebookへ重複実装しません。高次元入力モデル・高次元MultiTask・acquisition optimization・sequential BO・batch BO の実行コードは `benchmarks/`、その契約テストは `tests/benchmarks/` に集約します。

高次元MultiTaskの実行方法は [`docs/models/high_dimensional_multitask.md`](../docs/models/high_dimensional_multitask.md)、モデル選択は [`docs/models/high_dimensional_model_selection.md`](../docs/models/high_dimensional_model_selection.md) を参照してください。

## Notebook の一括実行

通常のCI対象となる軽量Notebookは次のコマンドで一括実行できます。

```bash
python examples/run_notebooks.py
```

1セルあたりのタイムアウトを変更する場合は `--timeout` を指定します。

```bash
python examples/run_notebooks.py --timeout 600
```

通常CIから除外している `07_saas_gp.ipynb` と `09_structured_output_gp.ipynb` も含めて実行する場合は、必要な optional dependency をインストールしてから `--include-slow` を付けます。

```bash
pip install -e ".[examples,fully-bayesian]"
python examples/run_notebooks.py --include-slow --timeout 900
```

## Notebook CI

GitHub Actions の `notebooks` job は Python 3.11 / CPU 環境で
`examples/run_notebooks.py` の `DEFAULT_NOTEBOOKS` を実行します。
実行対象の正本は同スクリプトのmanifestです。番号の一覧をここに重複管理しません。

`SLOW_NOTEBOOKS` の `07_saas_gp.ipynb` と
`09_structured_output_gp.ipynb` は通常の `notebooks` job から外れますが、
専用の `notebook-saas` / `notebook-structured` job で実行します。
`EXCLUDED_NOTEBOOKS` は通常の一括実行対象外で、個別のCI jobで実行するものと
手動実行を想定するものが含まれます。特定のNotebookのCI実行状況は
`.github/workflows/ci.yml` と関連workflowを確認してください。

`--include-slow` は `SLOW_NOTEBOOKS` のみ追加します。
`EXCLUDED_NOTEBOOKS` も一括実行する場合は `--include-excluded` を指定できます。
特定の1件を確認する場合は `--only ファイル名.ipynb` を使用してください。

CIでは `MPLBACKEND=Agg` を使用し、GUIを必要とせずMatplotlibの描画セルを実行します。

## 再現性

各 Notebook の冒頭付近で固定 seed を設定します。

```python
import torch

torch.manual_seed(0)
```

モデル固有の理由がない限り GP の例では `torch.double` を優先します。

## 実行時間

通常の Notebook は日常的に実行できる程度の軽さを目標とします。Fully Bayesian NUTS は例外で、ドキュメント用には sampling 設定を小さくします。計算負荷が高いNotebookは通常CIとは分離します。

## ドキュメント・Notebook・テストの役割

- [`docs/models.md`](../docs/models.md): どのモデルを選ぶか、なぜ選ぶかを説明します。
- `examples/notebooks/`: 各モデルをどのように使うかを実行可能な形で示します。
- `tests/`: 実装挙動と互換性を検証します。

Notebook は利用方法を示すドキュメントであり、unit test の代替ではありません。


## TuRBO

`examples/turbo.py` は `TuRBOStrategy` の最小 stateful loop です。モデルfit、acquisition
生成、local candidate最適化、評価、`update_state()`、必要時の`restart()`という責務分離を
そのまま示します。Mixed / MultiFidelity / constraints / robust utility の詳細は
`docs/optimization/turbo.md` を参照してください。

## Ordinal GP の比較ベンチマーク

[順序分類のベンチマーク](benchmarks/ordinal_active_learning.py)は、
連続入力とMixed入力に対して、Random・Predictive Entropy・BALDで
順序ラベルを追加する順番と保留データの指標を比較します。

```bash
python examples/benchmarks/ordinal_active_learning.py --seeds 3 --budget 5 --epochs 8
```

同じseed内の比較手法は初期ラベル、候補プール、保留データ、ラベル予算を共有します。
Accuracy・NLL・Brier score・ordinal MAEをCSVへ記録します。
これは合成データの再現可能な`q=1`比較であり、実環境での優劣を保証しません。
モデルの数理・利用APIは
[Ordinal GP 理論](../docs/theory/24_classification.md)、
[Ordinal GP Guide](../docs/guide/24_classification.md)と
[31番Notebook](notebooks/31_ordinal_classification_active_learning.ipynb)を参照してください。


### 統一Factory

[`62_unified_factories.ipynb`](notebooks/62_unified_factories.ipynb)：モデル・獲得関数・Optimizer・Search StrategyのFactory、回帰BO・Mixed制約・多目的・分類ALの候補提案。

[`63_capability_recommendation.ipynb`](notebooks/63_capability_recommendation.ipynb)：問題要件・適合判定・推薦構成から候補提案まで。

[`unified_study.ipynb`](../benchmarks/notebooks/unified_study.ipynb)：個別FactoryのBOループ、Study、Ask-and-Tell、履歴再開、Mixed制約、Benchmark比較。

### Decoupled Bayesian Optimization

[65. Decoupled BO 基礎](notebooks/65_decoupled_bo_basics.ipynb)：部分観測、EPIG、KG、HVKG、費用付き反復。

[66. Decoupled BO：評価費用・Mixed・バッチ・Multi-Fidelity](notebooks/66_decoupled_cost_mixed_multifidelity.ipynb)：費用モデル、候補制約、同時バッチ、忠実度選択。

[67. Decoupled BO：分類・順序回帰・異種出力](notebooks/67_decoupled_heterogeneous_classification.ipynb)：クラス確率、Particle KG、Active Learning、材料探索。

[68. Decoupled BO：Study・非同期評価](notebooks/68_decoupled_study_async.ipynb)：推薦、部分tell、pending、retry、予算、履歴再開。

[Decoupled BO：共通評価予算によるベンチマーク](../benchmarks/notebooks/decoupled_bo.ipynb)：多目的、制約、Mixed、忠実度、異種出力、paired bootstrap。

### 時系列Gaussian Process

[70. 時系列GPと時間カーネル](notebooks/70_temporal_gp.ipynb)：不規則時系列、時間カーネル比較、将来予測、固定時刻BO、Mixed・q-batch、独立多出力。

[71. 加法GPによる時系列成分分解](notebooks/71_additive_temporal_gp.ipynb)：成分別予測、成分間共分散、同時軌跡、識別困難性、固定時刻BO。

[72. 非定常時系列GP](notebooks/72_temporal_regimes.ipynb)：変化点・一時的変化・複数レジーム・変化スコア・固定時刻BO。

[73. GP-NAR / NARX](notebooks/73_gp_narx.ipynb)：ラグ構築、遅延・欠損、外部評価、分布ラグ、ラグ選択、実時間NARX、多変量・多ホライズン、Mixed・q-batch候補提案。

[74. 状態空間GP・Kalman Filter・非線形GP状態遷移](notebooks/74_state_space_gp.ipynb)：Matérn状態行列、離散化、Filter・Smoother、密行列GP照合、学習・予測、同時サンプル、BO・AL、Particle Filter・操作候補提案。

[75. 多出力・時空間Gaussian Process](notebooks/75_multioutput_spatiotemporal_gp.ipynb)：非同期観測、独立GP・ICM・LMC比較、共分散、完全・欠損格子、時空間予測、状態空間推論・学習、BO・AL・Mixed多目的候補提案。

[76. ロバスト時系列GP・観測不確実性](notebooks/76_robust_temporal_gp.ipynb)：Student-t・Contaminated・異分散、繰り返し測定と未来ノイズ、相関誤差・Colored Noise、ロバストFilter、入力シナリオ、打ち切り・Mixed・多目的候補提案。

[77. 大規模時系列GPと計算効率化](notebooks/77_scalable_temporal_gp.ipynb)：SKI・SVGP・Local GP・状態空間GP、誘導点、Mixed・多目的BO、AL、時間・メモリ・近似誤差比較。

[78. オンラインGP・忘却・適応的再学習](notebooks/78_online_temporal_gp.ipynb)：逐次条件付け、Kalman Filter、Weighted GP、Replay・Streaming SVGP、CUSUM、出力別適応更新、Mixed・多目的・制約付きBO・AL、Prequential比較・感度分析。

[79. 時系列の確率的予測](notebooks/79_temporal_forecasting.ipynb)：Direct・Recursive・Joint・Scenario、多変量LMC、不規則時刻・Mixed、状態空間・Streaming、CRPS・Energy Score、Rolling-origin比較、長期予測の時間計測。

[80. 時系列分類](notebooks/80_temporal_classification.ipynb)：二値・多クラス・順序、再帰・シナリオ・MultiTask、高度なモデル、校正・ドリフト、BO/AL候補提案と比較Benchmark。
- [81: Dynamic Bayesian Optimization](notebooks/81_dynamic_bo.ipynb)
- [82: Temporal Active Learning](notebooks/82_temporal_active_learning.ipynb)
- [83: 動的多目的・制約付き BO](notebooks/83_dynamic_multiobjective.ipynb)
- [84: 時間制約下の異種出力・多忠実度実験計画](notebooks/84_temporal_heterogeneous_decoupled.ipynb)：出力別履歴、期限付き EPIG・Particle KG、共同費用シナリオ、予約予算。
- [85: 時間適応型 Transfer BO](notebooks/85_temporal_transfer_bo.ipynb)：Prequential予測、TAF・RGPEの重み更新、将来時刻の共同バッチ候補提案。
- [86: 時間依存型 Causal BO](notebooks/86_temporal_causal_bo.ipynb)：時変GP-SCM、外生Context、異種介入、共同費用、非同期ask/tell。
- [87: Temporal Contextual BO and AL](notebooks/87_temporal_contextual_bo_al.ipynb)：予測Context、シナリオ別EI、費用考慮型AL、遅延観測。
- [88: Temporal Combinatorial BO and AL](notebooks/88_temporal_combinatorial_bo_al.ipynb)：二値グラフGP、有限候補・Hamming探索、離散摂動、遅延観測AL。
- [89: Temporal Mixed BO and AL](notebooks/89_temporal_mixed_bo_al.ipynb)：混合GP、固定時刻の共同BO、Alternating探索、Forecast・費用考慮型AL。
- [90: Dynamic Multi-region Trust Region BO](notebooks/90_dynamic_multi_region_bo.ipynb)：複数領域、共同Thompson Sampling、Forecast、遅延観測・回帰AL。
- [91: Temporal Model / Acquisition Factory](notebooks/91_temporal_factory.ipynb)：Builder検索・到着済み履歴・事後予測・将来時刻BO・Pending-aware AL・Mixed・状態空間予測。

### Physics-informed Gaussian Process

- [92. 物理平均関数と物理モデル統合](notebooks/92_physics_informed_foundation.ipynb)：残差GP、物理座標、制約付き物理パラメータ、無次元特徴量、外部シミュレータ、外部関数アンサンブルと残差GP。
- [93. Δ学習とGray-boxモデル](notebooks/93_physics_discrepancy.ipynb)：物理平均・乗法残差・アフィン補正の比較。
- [94. 物理カーネルと対称性](notebooks/94_physics_kernels.ipynb)：無次元特徴、有限群不変性、局所長さ尺度。
- [95. 微分観測GP](notebooks/95_physics_derivatives.ipynb)：関数値と部分的な偏微分観測の同時学習。
- [96. 物理演算子と制約](notebooks/96_physics_operators.ipynb)：微分方程式、境界条件、積分観測、形状知識。
- [97. Bayesian calibration](notebooks/97_physics_calibration.ipynb)：物理パラメータ推定、事後予測、校正済み物理平均によるBO・AL。
- [98. Physics-informed Multi-Fidelity](notebooks/98_physics_multifidelity.ipynb)：連続・離散忠実度、非線形伝播、目標忠実度BOと費用考慮型AL。
- [99. シンボリック方程式発見](notebooks/99_physics_symbolic.ipynb)：スパース同定、独立軌道検証、係数校正、残差GPとBO・AL。
- [100. 物理ダイナミクスと時系列GP](notebooks/100_physics_temporal.ipynb)：物理軌道、微分残差、確率状態方程式、オンライン更新、データ同化。

[Physics-informed学習経路](../docs/guide/README.md) に理論・実装・実行例の対応を示します。回帰ALは [Notebook 35](notebooks/35_regression_active_learning.ipynb)、動的BOは [Notebook 81](notebooks/81_dynamic_bo.ipynb) も参照してください。

### 不確実性定量化・感度分析

- [101. 不確実性定量化](notebooks/101_uncertainty_quantification.ipynb)
- [102. 感度分析](notebooks/102_sensitivity_analysis.ipynb)
- [103. UQ能動学習とロバストBO](notebooks/103_uq_active_learning_robust_bo.ipynb)

### 関数データのGP・ベイズ最適化・能動学習

[理論](../docs/theory/37_functional_gp.md) ・ [実装ガイド](../docs/guide/37_functional_gp.md)

- [104. 関数データの格子・基底・距離](notebooks/104_functional_data.ipynb)
- [105. 焼成温度の履歴から品質を予測する](notebooks/105_functional_input.ipynb)
- [106. スペクトル予測と不確実性](notebooks/106_functional_output.ipynb)
- [107. 入力波形から応答波形への写像](notebooks/107_functional_paired.ipynb)
- [108. 目標曲線に近づけるベイズ最適化](notebooks/108_functional_target_bo.ipynb)
- [109. 実行可能な焼成プロファイルを設計する](notebooks/109_functional_profile_bo.ipynb)
- [110. 曲線全体と部分観測の能動学習](notebooks/110_functional_active_learning.ipynb)
- [111. 熱応答の多目的最適化と確率制約](notebooks/111_functional_risk.ipynb)
- [112. 忠実度・観測費用と大規模な曲線予測](notebooks/112_functional_fidelity.ipynb)
- [113. Factory・Studyと実験の再開](notebooks/113_functional_workflow.ipynb)

## 逆問題・ベイズ逆解析・SBI

[理論](../docs/theory/38_inverse_problems.md) ・ [実装ガイド](../docs/guide/38_inverse_problems.md)

- [114. 欠測のある観測から切片と傾きを推定する](notebooks/114_inverse_gaussian.ipynb)
- [115. 逆解析のための追加シミュレーションを選ぶ](notebooks/115_inverse_active.ipynb)
- [116. シミュレーションから尤度を使わずに推定する](notebooks/116_inverse_sbi.ipynb)
