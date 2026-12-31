# robotorchan ドキュメント

このディレクトリは、robotorchan の利用方法、モデル選択、理論、ベンチマーク、開発者向け情報をまとめる入口です。

## ドキュメントの読み方

目的に応じて、次の順で参照してください。

### robotorchan を使いたい

1. [Installation](getting_started/installation.md) で利用環境を準備する
2. [Quickstart](getting_started/quickstart.md) で共通 API を確認する
3. [Model selection](getting_started/model_selection.md) で問題設定に合うモデル候補を絞る
4. [モデル概要・使い所](models.md) で個別モデルの用途と制約を確認する
5. [理論ガイド](theory/README.md) でモデルの仮定と理論的背景を確認する
6. [Notebook 一覧](../examples/README.md) から対応する実行例を試す

モデルファミリー別の詳細は [Model guides](models/README.md) に整理しています。内容を削減せず、利用ガイド・Theory・Notebookを相互に辿れる構成を維持します。

### 予測・探索結果を可視化したい

[可視化API](guide/visualization.md) では GP・BO・AL・時系列・物理・因果の描画と、レポート向け設定・保存方法を説明します。

### 統一Factoryで構成を選びたい

[Capability-aware workflow](capability_workflow.md) では公開名による生成、問題要件、適合判定、推薦、Study連携を説明します。

- [62: 個別Factory](../examples/notebooks/62_unified_factories.ipynb)
- [63: Capability・Recommendation](../examples/notebooks/63_capability_recommendation.ipynb)
- [64: Study・Benchmark](../benchmarks/notebooks/unified_study.ipynb)

### 測定値から未知パラメータを推定したい

[逆問題の理論](theory/38_inverse_problems.md)と[実装ガイド](guide/38_inverse_problems.md)で、既存の校正モデルとの使い分けを説明します。
[Notebook 114〜116](../examples/README.md#逆問題ベイズ逆解析sbi) は解析解の確認、GP による追加計算の選択、確率的シミュレーターによる推論の順に進みます。

### 物理知識を利用したGPを構成したい

[Physics-informed GPの基礎](guide/physics_informed_foundation.md) で物理平均関数、物理パラメータ、座標変換を確認できます。
[Bayesian calibration](guide/physics_calibration.md) では未知物理パラメータの推論と予測不確実性を扱います。
[Physics-informed Multi-Fidelity](guide/physics_multifidelity.md) では物理平均、階層残差、非線形予測と費用考慮型探索を扱います。
[シンボリック方程式と残差GP](guide/physics_symbolic.md) では候補項同定、軌道検証、係数校正とBO・ALへの接続を扱います。
[物理ダイナミクスと時系列GP](guide/physics_temporal.md) では物理軌道、微分残差と不確実性伝播を扱います。

### 時系列を予測・最適化したい

[時系列予測](guide/temporal_forecasting.md)、[Dynamic BO](guide/dynamic_bo.md)、
[Temporal Active Learning](guide/temporal_active_learning.md) を参照してください。

### ベイズ実験計画を行いたい

情報利得、Gaussian optimal design、モデル識別、EVSI と費用・ロバスト性の扱いは
[理論](theory/acquisition/09_active_learning.md) と [実装ガイド](guide/acquisition/09_active_learning.md)、
[Notebook 35](../examples/notebooks/35_regression_active_learning.ipynb) を参照してください。

### 理論を学びたい

[理論ガイド](theory/README.md) は、ベイズ最適化、Gaussian Process、獲得関数から、高次元・ロバスト・入力不確かさ・次元削減までを扱います。

### 安全制約付きベイズ最適化を扱いたい

- [Safe BOの理論](theory/25_safe_bayesian_optimization.md)
- [Safe BOの実装ガイド](optimization/safe_bayesian_optimization.md)
- [日本語利用Notebook](../examples/notebooks/50_safe_bo_usage_guide.ipynb)
- [比較Notebook](../benchmarks/notebooks/safe_bo.ipynb)

### 因果ベイズ最適化を学びたい

- [Causal BOの理論](theory/28_causal_bayesian_optimization.md)
- [Causal BOの実装ガイド](guide/28_causal_bayesian_optimization.md)
- [介入候補提案とAsk-and-Tell Notebook](../examples/notebooks/58_causal_bayesian_optimization.ipynb)
- [Causal BOとGP-BO・Random比較Notebook](../benchmarks/notebooks/causal_bo.ipynb)

### 最近のBO拡張を使いたい

探索機能の入口は [Optimization guides](optimization/README.md) です。
Safe BO は [実装ガイド](optimization/safe_bayesian_optimization.md)、
TuRBO-m は [専用ガイド](optimization/turbo-m.md) を参照してください。
Mixed・q-batch・候補制約の組合せは
[対応表](optimization/constraint-support-matrix.md) を先に確認してください。
Preference BO のモデル入口は [モデルガイド](models/README.md)、
組合せ探索の公開入口は `robotorchan.optim` です。

### 高次元問題を扱いたい

- [高次元入力](models/high_dimensional_inputs.md)
- [高次元出力](models/high_dimensional_outputs.md)
- [高次元 Multi-task](models/high_dimensional_multitask.md)
- [モデル選択](models/high_dimensional_model_selection.md)
- [探索戦略](optimization/high_dimensional_search.md)
- [TuRBO](optimization/turbo.md)

### Robust / Noise / Input uncertainty を扱いたい

入口は [モデルファミリー別ガイド](models/README.md) です。Robust / Noise と Input uncertainty を分けて、生成機構ごとの選択基準と個別モデルへの導線を整理しています。

### 開発・設計情報を確認したい

現在は次の文書があります。

- [Architecture](../docs-internal/architecture/architecture.md)
- [Acquisition architecture](../docs-internal/architecture/acquisition-architecture.md)
- [Model design guidelines](../docs-internal/contracts/model_design_guidelines.md)
- [Unified search space design](../docs-internal/contracts/unified-search-space-design.md)
- [Unified Factory design](../docs-internal/contracts/unified_factory_design.md)
- [Training API](development/training_api.md)
- [Executable Notebook Documentation](../docs-internal/maintenance/notebook-executable-documentation.md)
- [Notebook executable-documentation architecture](../docs-internal/architecture/notebook-executable-documentation-architecture.md)
- [Notebook authoring standard](../docs-internal/maintenance/notebook-authoring-standard.md)
- [Notebook CI](../docs-internal/maintenance/notebook-ci.md)
- [Objective / PosteriorTransform](optimization/objective-posterior-transform.md)
- [Release procedure](development/releasing.md)

現在も有効な設計原則・公開契約は `docs-internal/`、開発者向け解説・リリース手順は `docs/development/` に整理しています。過去のPhase記録や監査結果は [Project records](../.github/project-records/README.md) とGit/PR履歴で追跡します。

## 情報設計

ドキュメントは次の責務で整理しています。

| 区分 | 責務 |
|---|---|
| Getting Started | インストール、Quickstart、最初のモデル選択 |
| Models | 何を使うか、使い所、API、制約、関連モデル |
| Optimization | 探索戦略、獲得・最適化側の実務ガイド |
| Theory | なぜ使えるか、数式、統計的仮定 |
| Benchmarks | 比較条件、評価方法、実験結果 |
| Guide | 理論と実装の対応、処理経路、APIの使い分け |
| Development | 開発者向け解説、学習API、リリース手順 |
| Engineering documentation (`docs-internal/`) | architecture、設計原則、API・数値契約、Notebook・CIの保守規則 |
| Project records (`.github/project-records/`) | 過去の設計・移行・監査記録 |

## 網羅性に関する方針

再編では「短くすること」を目的にしません。

- 公開モデルの説明を削除しない
- 数式・仮定・制約・注意事項を要約によって失わない
- Mixed、Multi-task、Robust、Reduced などの派生モデルも対象にする
- モデルファミリーへ統合する場合も、個別モデルの差異を明示する
- User guide / Theory / Notebook の3方向から各公開モデルへ到達できる状態を維持する
- 実装を source of truth として documentation coverage を検証する

現在の機械可読な対応表は [model_coverage.json](model_coverage.json) です。

## 現在の構造

```text
docs/
├── README.md
├── getting_started/
├── models/
├── optimization/
├── theory/
├── guide/
├── benchmarks/
└── development/
```

旧パス維持のための互換文書や旧名エイリアスは作らず、参照側を現在の構造へ完全移行します。

## Coverage status

現在の public model 件数や各ドキュメント対応は `model_coverage.json` を参照してください。
このファイルは `MODEL_REGISTRY` から生成されるため、README に件数を重複して固定しません。

coverage は「ファイルが存在する」だけではなく、モデル選択 → 統計的仮定 → 実行例へ辿るためのナビゲーション契約として扱います。代表Notebookは同じモデルファミリーや学習契約を共有する複数variantを扱う場合があります。

## 理論から実装へ進む

[Getting Started](getting_started/README.md) → [Theory](theory/README.md) → [Guide](guide/README.md) → [Models](models/README.md) → [Notebook](../examples/README.md) の順に学習できます。各資料には独立してアクセスできます。

開発者向けの解説は [Development](development/README.md)、実装の必須条件は [Engineering documentation](../docs-internal/README.md)、過去の監査結果は [Project records](../.github/project-records/README.md) に分けています。

## 不確実性定量化・感度分析

[UQ・感度分析のQuickstart](getting_started/uq_sensitivity.md) から、解析値との比較と学習済みGPへの適用を試せます。

- 不確実性定量化：[理論](theory/34_uncertainty_quantification.md)・[実装ガイド](guide/34_uncertainty_quantification.md)・[Notebook 101](../examples/notebooks/101_uncertainty_quantification.ipynb)
- 感度分析：[理論](theory/35_sensitivity_analysis.md)・[実装ガイド](guide/35_sensitivity_analysis.md)・[Notebook 102](../examples/notebooks/102_sensitivity_analysis.ipynb)
- UQ能動学習とロバストBO：[理論](theory/36_uq_active_learning_robust_bo.md)・[実装ガイド](guide/36_uq_active_learning_robust_bo.md)・[Notebook 103](../examples/notebooks/103_uq_active_learning_robust_bo.ipynb)
- 関数データのGP・BO・AL：[理論](theory/37_functional_gp.md)・[実装ガイドとNotebook 104〜113](guide/37_functional_gp.md)
