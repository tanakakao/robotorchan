# robotorchan

[![CI](https://github.com/tanakakao/robotorchan/actions/workflows/ci.yml/badge.svg)](https://github.com/tanakakao/robotorchan/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)

`robotorchan` は [BoTorch](https://botorch.org/) をベースにした、ベイズ最適化・Active Learning 向けの研究開発用 Python ライブラリです。

BoTorch-native なモデル構成を維持しながら、raw training data の保持、`supports_fit` / `fit()` / `make_mll()` などの学習インターフェースと、高次元・Mixed・Robust・Multi-task / Multi-output 問題向けのモデルや探索戦略を提供します。時系列予測、物理知識の活用、ベイズ実験計画、不確実性定量化・感度分析まで、研究開発の予測と意思決定を支援します。

## 主な特徴

- **BoTorch-native**: BoTorch / GPyTorch のモデル・posterior・acquisition function と組み合わせやすい設計
- **モデル学習 API**: raw training data、`supports_fit` / `supports_mll`、対応モデルの `fit()` / `make_mll()` を提供。学習方式はモデルごとに異なります
- **幅広い surrogate**: 標準 GP、Mixed、Multi-Fidelity、Multi-task / Multi-output、Robust / Noise / Input uncertainty をサポート
- **高次元・表現力**: PCA / PLS / Random Projection、AE / VAE、SAAS、DeepGP、Infinite-width BNN GP、Spectral Mixture GP を提供
- **Non-GP surrogate**: Random Forest、Extra Trees、Gradient Boosting、NGBoost を対応する探索フローで利用可能
- **Classification / Active Learning**: 二値・多クラス・順序回帰GP、robust・uncertain-input、non-GP・ensemble分類とEntropy、BALD、Margin、Probability Variance、Latent qStraddleを提供
- **統一Factory・構成選択**: モデル、獲得関数、Optimizer、Search Strategyを公開名から生成し、問題要件に基づく適合判定と推薦を利用可能
- **Study / Ask-and-Tell**: スカラー目的BOの試行管理、バッチ提案、早期終了、部品スケジュール、再学習間隔、履歴復元、DataFrame出力
- **探索戦略の分離**: REMBO、HeSBO、ALEBO、TuRBO、BAxUS、tree ensemble search などを `SearchStrategy` として利用可能
- **時系列・物理知識**: 時系列GP、状態空間、オンライン更新、確率的予測、物理平均・残差GP、微分観測、校正・データ同化
- **実験計画・UQ**: 情報利得、最適実験計画、EVSI、入力不確かさの伝播、感度分析
- **可視化**: 学習済みモデル・獲得関数・探索履歴の描画、元の入力空間での断面グリッド、観測点・候補点の表示
- **実行可能な資料**: モデル選択ガイド、理論ドキュメント、Jupyter Notebook を同じリポジトリで管理

## Quick Start

開発版をインストール（PyPI公開前）:

```bash
git clone https://github.com/tanakakao/robotorchan.git
cd robotorchan
pip install -e .
```

最小の GP fitting / posterior prediction:

```python
import torch
from robotorchan.models import SingleTaskGP

train_X = torch.rand(20, 2, dtype=torch.double)
train_Y = torch.sin(2 * torch.pi * train_X[:, :1]) + 0.2 * train_X[:, 1:2]

model = SingleTaskGP(train_X=train_X, train_Y=train_Y)
model.fit()

posterior = model.posterior(torch.rand(5, 2, dtype=train_X.dtype))
print(posterior.mean)
```

`SingleTaskGP.fit()` は内部でBoTorchの `fit_gpytorch_mll(model.make_mll())` を呼び出します。
直接MLLを最適化する従来の書き方も利用できます。

学習方式はモデルによって異なります。標準・Mixed・MultiTask・MultiFidelityの
対応Exact GPでは `fit()`、Variational GP・二値分類GPではELBO学習用の
`fit(epochs=..., lr=...)`、Fully Bayesian SAASではNUTS用の `fit()`、
Joint Neural GPでは固有の `training_loss()` を最適化する `fit()` を使用します。
すべてのモデルが `fit()` に対応するわけではなく、引数も共通ではありません。
詳細は [学習API対応表](docs/development/training_api.md) を参照してください。

より詳しいモデル選択と実行例は [モデルガイド](docs/models.md) と [examples](examples/README.md) を参照してください。

単目的BOの候補生成まで進める場合や、Study・Factory・専門APIの使い分けを確認する場合は
[Quickstartの利用経路](docs/getting_started/quickstart.md)を参照してください。
混合変数では [探索空間ガイド](docs/optimization/mixed-variable-space.md) に
直接指定と再利用する探索空間の両方を掲載しています。

## ベイズ最適化の実行フローと拡張

robotorchan では、**surrogate model** で目的関数や制約の事後分布を学習し、
**acquisition function** で次の観測候補の価値を定義し、
**optimizer / search strategy** でその候補を探索します。
モデル・獲得関数・探索アルゴリズムは別々の責務を持ちます。

- **単目的・多目的・Active Learning**: BoTorch 標準の獲得関数を優先し、分類・境界探索・情報量に関する拡張も利用できます。
- **候補最適化**: BoTorch、Random、Sobol、DE、CMA-ES、GA、PSO、Hybrid などの backend を公開 dispatcher から選択できます。多目的探索では NSGA-II 系の対応範囲を個別に確認してください。
- **Mixed / q-batch / 既知の入力制約**: 連続・整数・カテゴリ変数、joint / sequential な候補選択、線形・非線形・候補間制約は、backend と acquisition の組合せによって対応範囲が異なります。すべての組合せを保証するものではありません。
- **局所探索**: TuRBO-1 / TuRBO-m や離散 trust region など、状態を持つ探索戦略を扱います。
- **Safe BO**: 未知の出力安全制約をモデル化し、安全と判定された候補集合から提案します。理論上の無条件の安全保証を意味しません。
- **Preference BO**: PairwiseGP と比較観測を使う選好ベースの探索を扱います。
- **Transfer BO**: 過去タスク情報を活用する Warm-start / RGPE / TAF 系のワークフローを扱います。
- **Combinatorial BO**: Hamming 近傍、離散 trust region、BOCS / COMBO 系の候補探索を扱います。
- **Cost-aware / Multi-Fidelity**: fidelity と評価コスト・予算を考慮した探索を扱います。
- **Contextual BO**: 観測された文脈と操作可能な変数を区別して提案します。
- **Causal BO**: 既知の因果構造と介入を用いた候補提案・Ask-and-Tell を扱います。観測データからの一般的な因果発見を意味しません。
- **Dynamic BO / Temporal AL**: 評価時刻・観測履歴を考慮して候補選択や観測計画を行います。

各拡張の実装済み・部分対応・制限は [Optimization guides](docs/optimization/README.md)、
[optimizer別の制約対応表](docs/optimization/constraint-support-matrix.md)、
[Notebook一覧](examples/README.md) から確認してください。

## 統一FactoryとCapability-aware workflow

問題要件を `ProblemSpec` で宣言し、model registry、selector、model-acquisition compatibility、recommendation、capability benchmark を一貫した metadata で接続します。モデル名から能力を推測せず、互換候補と不適合理由を明示的に扱います。

手法が決まっている通常の分析では、クラスや実質的な構築処理を持つ
`make_*` 関数の直接呼び出しを基本とします。Factoryは設定ファイル、
動的な手法選択や比較実験で公開名から同じ実装を生成するための任意の入口です。

```python
from robotorchan.models import create_model
from robotorchan.acquisition import create_acquisition
from robotorchan.optim import create_optimizer

model = create_model("SingleTaskGP", train_X, train_Y)
model.fit()
acq = create_acquisition("qLogExpectedImprovement", model=model, best_f=train_Y.max())
bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=train_X.dtype)
optimize = create_optimizer("sobol", raw_samples=64, seed=17)
candidates, values = optimize(acq, bounds, q=2)
```

`list_models()`、`list_acquisitions()`、`list_optimizers()`、
`list_search_strategies()` で公開名を確認できます。
`create_search_strategy()` は既存のStrategyインスタンスを生成します。

`evaluate_components()` は個別の適合性、`check_compatibility()` は構成全体の適合性、
`recommend()` は適合候補を返します。回帰・二値分類・多クラス分類・順序回帰を区別し、
静的判定を性能ランキングや実行保証とはみなしません。
スカラー目的BOでは選択した推薦構成を `create_study(recommendation=...)` に渡せます。

詳細は [Capability-aware workflow](docs/capability_workflow.md) と以下の実行例を参照してください。

- [62: 個別Factory](examples/notebooks/62_unified_factories.ipynb)
- [63: Capability・Recommendation](examples/notebooks/63_capability_recommendation.ipynb)
- [64: Study・Ask-and-Tell・Benchmark](benchmarks/notebooks/unified_study.ipynb)

## Study から直接可視化

連続変数とカテゴリ変数が混在する場合も、モデルや描画用グリッドを自分で組み立てずに
変数名で比較できます。最適化後の完了試行から確認用モデルを学習・再利用します。

```python
from robotorchan.study import Categorical, Continuous, create_study
from robotorchan.visualization import plot_acquisition, plot_posterior

study = create_study(
    search_space={"x": Continuous(0, 1), "cat": Categorical([0, 1, 2])},
    direction="maximize",
    n_initial_trials=6,
    seed=17,
)
study.optimize(
    lambda t: -((t.params["x"] - 0.7) ** 2) + 0.1 * t.params["cat"],
    max_evaluations=6,
)
plot_posterior(study=study, dimension="x", group_by="cat")
plot_acquisition(study=study, dimension="x", group_by="cat")
```

対応する単一目的Studyは `study.fit().model` と `study.acquisition` からも確認できます。
モデル学習を伴わない探索履歴や候補点の診断、部分観測Studyの観測済みPareto前線にも対応します。
対応条件は [可視化ガイド](docs/guide/visualization.md)、
実行例は [Notebook 46](examples/notebooks/46_study_ask_tell_mixed_q_batch.ipynb) を参照してください。

### Study のバッチ反復と実験予算

`create_study(n_initial_trials=3, ...)` は初期完了観測の目標数を設定します。
`study.optimize(objective, n_trials=10, q=3)` は初期3点に加えて3候補ずつ10回、
合計33評価を行います（新規Study、失敗や早期停止がない場合）。
実験数を制限する場合は `max_evaluations=20` を同じ呼び出しに指定します。
旧仕様の総評価回数を維持する場合は `n_trials=N` を `max_evaluations=N` に変更してください。
詳細は [Study実行制御ガイド](docs/guide/study_optimization_control.md) を参照してください。

## Decoupled Bayesian Optimization

設計点と測定項目を同時に選択し、部分観測を用いて評価予算を配分します。
独立GPのKG・EPIG、BoTorch native HVKG / MFHVKG、異種出力のParticle KGとActive Learningを利用できます。
`optimize_acqf_decoupled` は候補点・評価マスク・ランキング値を返し、
`create_decoupled_proposer` はStudyの部分tell・非同期評価へ接続します。
対応するモデル、optimizer、pending、制約の組合せは獲得関数ごとに異なります。

[理論](docs/theory/33_decoupled_bayesian_optimization.md) /
[実装ガイド](docs/guide/33_decoupled_bayesian_optimization.md) /
[比較実験](benchmarks/README.md)

| Notebook | 内容 |
| --- | --- |
| [65](examples/notebooks/65_decoupled_bo_basics.ipynb) | 部分観測・KG・EPIG・HVKG |
| [66](examples/notebooks/66_decoupled_cost_mixed_multifidelity.ipynb) | 費用・Mixed・バッチ・忠実度 |
| [67](examples/notebooks/67_decoupled_heterogeneous_classification.ipynb) | 回帰・二値・多クラス・順序分類 |
| [68](examples/notebooks/68_decoupled_study_async.ipynb) | Study・部分tell・pending・retry |
| [69](benchmarks/notebooks/decoupled_bo.ipynb) | 共通予算比較・統計的評価 |


## 高度な予測・実験計画・解析

機能ごとに公開名前空間と利用ガイドが異なります。モデル、獲得関数、探索器を
直接組み合わせる方法を基本とし、Factory や専用ワークフローは必要な場合に利用します。

| 領域 | 公開 API の入口・利用ガイド | 実行例・理論 |
| --- | --- | --- |
| Contextual BO | `robotorchan.optim.ContextualOptimizer`、[Guide](docs/guide/29_contextual_bayesian_optimization.md) | [60](examples/notebooks/60_contextual_bayesian_optimization.ipynb) |
| Causal BO | `robotorchan.causal`、[Guide](docs/guide/28_causal_bayesian_optimization.md) | [58](examples/notebooks/58_causal_bayesian_optimization.ipynb) |
| 時系列GP・確率予測 | `robotorchan.models.temporal` / `robotorchan.temporal`、[予測Guide](docs/guide/temporal_forecasting.md) | [70–80](examples/README.md#時系列gaussian-process) |
| Dynamic BO / Temporal AL | `optimize_acqf_at_time`、`run_dynamic_bo`、[Dynamic BO](docs/guide/dynamic_bo.md)・[Temporal AL](docs/guide/temporal_active_learning.md) | [81](examples/notebooks/81_dynamic_bo.ipynb)・[82](examples/notebooks/82_temporal_active_learning.ipynb) |
| Physics-informed GP | `robotorchan.physics`、[基礎Guide](docs/guide/physics_informed_foundation.md) | [92–100](examples/README.md#physics-informed-gaussian-process) |
| Bayesian experimental design | `qBayesianInformationGain`、`qGaussianOptimalDesign`、`qExpectedValueOfSampleInformation` などの獲得関数 | [理論](docs/theory/acquisition/09_active_learning.md)・[Guide](docs/guide/acquisition/09_active_learning.md)・[35](examples/notebooks/35_regression_active_learning.ipynb) |
| UQ・感度分析 | `robotorchan.uq` / `robotorchan.sensitivity` | [理論34–36](docs/theory/README.md)・[101–103](examples/README.md#不確実性定量化感度分析) |
| 逆問題・ベイズ逆解析・SBI | `robotorchan.inverse`、[実装と移行](docs/guide/38_inverse_problems.md) | [理論38](docs/theory/38_inverse_problems.md)・[114–116](examples/README.md#逆問題ベイズ逆解析sbi) |
| 可視化 | `robotorchan.visualization`、[可視化API](docs/guide/visualization.md) | [01](examples/notebooks/01_single_task_gp.ipynb)・[32](examples/notebooks/32_standard_acquisition.ipynb) |
| 設定ベースの構成 | `robotorchan.configuration` の `build_component`、`validate_config` | [Capability-aware workflow](docs/capability_workflow.md) |

物理コンポーネントは対応する既存 GP に組み込みます。すべてのモデル・獲得関数・
Mixed / q-batch / 制約の組合せや全機能の設定対応を保証するものではありません。
実験計画の獲得関数は、入力契約に対応する optimizer と組み合わせて利用します。

## ライブラリ比較

ベイズ最適化と能動学習の比較結果は[日本語レポート](docs/benchmarks/cross_library/README.md)と[英語レポート](docs/benchmarks/cross_library/report_en.md)で確認できます。[再現手順](docs/benchmarks/cross_library/reproduction.md)には、小規模な実験の実行と、保存済み結果から図表を再生成するNotebookを掲載しています。

[実データ応用事例](examples/notebooks/case_studies/README.md)では、材料、製造品質、工学設計、能動学習の26事例で、公開データの前処理から次の候補の選択まで実行できます。
[誘電体セラミックスの研究計画](examples/notebooks/research_workflows/dielectric_ceramic_experiment_design.ipynb)では、試作候補を選び、温度別の測定CSVを取り込んで次の試験を提案します。

## ドキュメント

目的に応じて次の順に進むと、モデル選択から理論、実行例まで辿れます。

1. **環境を準備する:** [Installation](docs/getting_started/installation.md)
2. **最小例を動かす:** [Quickstart](docs/getting_started/quickstart.md)
3. **問題構造から候補を絞る:** [Model selection](docs/getting_started/model_selection.md)
4. **モデル詳細を確認する:** [Model guides](docs/models/README.md)
5. **理論を確認する:** [Theory](docs/theory/README.md)
6. **獲得関数・探索を確認する:** [Optimization guides](docs/optimization/README.md)
7. **コードを動かす:** [Examples / Notebook一覧](examples/README.md)

理論から実装へ進むには [日本語実装ガイド](docs/guide/README.md) を参照してください。開発の必須条件は [内部契約](docs-internal/README.md)、過去の検証は [プロジェクト記録](.github/project-records/README.md) にまとめています。

より専門的な課題では次のドキュメントを参照してください。

- **理論から理解する:** [`docs/theory/README.md`](docs/theory/README.md)
- **獲得関数を理解する:** [`docs/theory/acquisition/README.md`](docs/theory/acquisition/README.md)
- **獲得関数・探索を使う:** [`docs/optimization/README.md`](docs/optimization/README.md)
- **最初のモデル選択:** [`docs/getting_started/model_selection.md`](docs/getting_started/model_selection.md)
- **モデル全体索引:** [`docs/models.md`](docs/models.md)
- **モデルファミリー詳細:** [`docs/models/README.md`](docs/models/README.md)
- **高次元モデルを選ぶ:** [`docs/models/high_dimensional_model_selection.md`](docs/models/high_dimensional_model_selection.md)
- **Robust / Noise / Uncertaintyを選ぶ:** [`docs/models/robust_noise.md`](docs/models/robust_noise.md)
- **高次元出力モデルを選ぶ:** [`docs/models/high_dimensional_outputs.md`](docs/models/high_dimensional_outputs.md)
- **実際にどう使うか:** [`examples/README.md`](examples/README.md)
- **Notebook体系と責務:** [`docs-internal/maintenance/notebook-executable-documentation.md`](docs-internal/maintenance/notebook-executable-documentation.md)
- **高次元の探索戦略:** [`docs/optimization/high_dimensional_search.md`](docs/optimization/high_dimensional_search.md)
- **設計方針・内部構造:** [`docs-internal/architecture/architecture.md`](docs-internal/architecture/architecture.md)
- **リリース手順:** [`docs/development/releasing.md`](docs/development/releasing.md)

モデルごとの実行可能な Jupyter Notebook は [`examples/notebooks/`](examples/notebooks/) にあります。

焼成プロファイルの設計、目標スペクトルの探索、測定座標の選択には、[関数データのGP・BO・ALの理論](docs/theory/37_functional_gp.md) と [実装ガイド・Notebook 104〜113](docs/guide/37_functional_gp.md) を参照してください。

ベイズ最適化を初めて学ぶ場合は、[`ベイズ最適化とは`](docs/theory/01_bayesian_optimization.md) → [`Gaussian Process`](docs/theory/02_gaussian_process.md) → [`Kernel`](docs/theory/03_kernel.md) → [`Acquisition Function`](docs/theory/04_acquisition_function.md) → [`Mixed Variables`](docs/theory/05_mixed_variables.md) → [`Multi-Fidelity`](docs/theory/06_multi_fidelity.md) → [`Multi-task / Multi-output`](docs/theory/07_multitask_multioutput.md) → [`High-dimensional GP`](docs/theory/08_high_dimensional_gp.md) → [`Variational GP`](docs/theory/09_variational_gp.md) → [`Preference Learning`](docs/theory/10_preference_learning.md) → [`Structured Output`](docs/theory/11_structured_output.md) → [`Hierarchical / Contextual GP`](docs/theory/12_hierarchical_contextual_gp.md) → [`Model Selection`](docs/theory/13_model_selection.md) までを基礎編として読み、その後は課題に応じて [`Robust Gaussian Process`](docs/theory/14_robust_gaussian_process.md) 〜 [`Advanced High-dimensional GP Models`](docs/theory/21_advanced_high_dimensional_models.md)、[`Expressive GP Models`](docs/theory/22_expressive_gp.md)、[`Non-GP Surrogates`](docs/theory/23_non_gp_surrogates.md) を参照してください。獲得関数の詳細理論は [`docs/theory/acquisition/`](docs/theory/acquisition/README.md) に独立して整理しています。

## インストール

初回PyPI公開まではリポジトリから開発版を利用します。公開後は `pip install robotorchan` でインストールできます。

```bash
git clone https://github.com/tanakakao/robotorchan.git
cd robotorchan
pip install -e .
```

Fully Bayesian SAASを利用する場合:

```bash
pip install -e ".[fully-bayesian]"
```

Notebook 例も動かす場合:

```bash
pip install -e ".[examples,dataframe]"
```

Fully Bayesian SAAS の例も動かす場合:

```bash
pip install -e ".[examples,dataframe,fully-bayesian]"
```

その他の optional dependency（可視化の Matplotlib / Plotly、tree、NGBoost、NetworkX、CMA-ES など）は [Installation](docs/getting_started/installation.md) を参照してください。

## モデル共通規約

多くの supervised wrapper は、BoTorch の予測挙動を維持したまま次の情報を保持します。

```python
model.raw_train_X
model.raw_train_Y
model.raw_train_Yvar
model.raw_data
model.raw_data_names
model.supports_mll
model.make_mll()
```

`raw_*` は **wrapper 構築時に渡された入力のスナップショット** です。

`condition_on_observations()` や `fantasize()` 後の現在の学習状態を表すものではありません。現在状態には BoTorch ネイティブの `train_inputs` / `train_targets` を使用してください。

## 利用可能なモデル

robotorchan の public model API は多数の派生モデルを含むため、README ではモデルファミリーを示します。完全な public API と各モデルの Guide / Theory / Notebook 対応は [モデルガイド](docs/models.md) と [model coverage](docs/model_coverage.json) を参照してください。

| ファミリー | 代表的なモデル・機能 |
|---|---|
| Classification | Binary、Multiclass、Ordinal、Mixed、MultiTask、SAAS、reduced、ALEBO、Joint Encoder、DeepGP分類 |
| Standard / Mixed / Multi-Fidelity | `SingleTaskGP`, `MixedSingleTaskGP`, `SingleTaskMultiFidelityGP` |
| Multi-task / Multi-output | `MultiTaskGP`, `KroneckerMultiTaskGP`, `ModelListGP`, Mixed / heterogeneous variants |
| High-dimensional / Reduction | PCA, PLS, Random Projection, AE / VAE, Joint Encoder, SAAS, MAP-SAAS, ALEBO |
| Robust / Noise / Uncertainty | Student-t, contaminated observation, heteroskedastic, replicate noise, uncertain input, nonstationary, relevance pursuit |
| Expressive GP | DeepGP, Infinite-width BNN GP, Spectral Mixture GP and Mixed / MultiTask variants |
| Structured / Contextual | Pairwise, HigherOrder, LatentKronecker, hierarchical / contextual GP |
| Non-GP surrogate | Random Forest, Extra Trees, Gradient Boosting, Histogram Gradient Boosting, `NGBoostSurrogate` |
| Temporal / State-space | `StateSpaceMaternGP`, `StreamingVariationalGP`, temporal kernel / forecast helpers |
| Physics-informed | 物理平均・カーネル・演算子・残差学習・校正のコンポーネント（`robotorchan.physics`） |

特に MultiTask / Kronecker、Mixed、reduced、robust、expressive 系には複数の組み合わせがあります。クラス名をREADMEへ重複して固定せず、`robotorchan.models.__all__` と [model_coverage.json](docs/model_coverage.json) で同名前空間のモデル対応を追跡します。分類は `robotorchan.models.classification`、時系列専用モデルは `robotorchan.models.temporal` の公開 API も参照してください。

### Acquisition / Active Learning

BoTorch 標準の acquisition function をそのまま利用できることを基本とし、robotorchan 固有の Active Learning / sampling 拡張として `qPosteriorVariance`, `qPosteriorStd`, `qStraddle`, `qRandomizedStraddle`, `qBoundaryVariance`, `ExpectedPredictiveInformationGain`、分類向けの `PredictiveEntropy`, `MarginUncertainty`, `ProbabilityVariance`, `BALD`, `LatentStraddle`、Thompson candidate selection などを提供します。

理論は [Acquisition Function Theory](docs/theory/acquisition/README.md)、利用方法と適用範囲は [Optimization guides](docs/optimization/README.md) と [Acquisition integration status](docs-internal/contracts/optimization/acquisition-integration.md) を参照してください。

## 特殊な学習方法

すべてのモデルが通常の Exact MLL 学習を使うわけではありません。

### Variational GP

`SingleTaskVariationalGP.make_mll()` は `VariationalELBO` を返します。minibatch 学習では全データ件数を `num_data` として扱います。

### Fully Bayesian SAAS

Fully Bayesian SAAS は MLL fitting ではなく NUTS を使います。

```python
from botorch.fit import fit_fully_bayesian_model_nuts

fit_fully_bayesian_model_nuts(model)
```

このため `supports_mll=False` です。

### PairwiseGP

Preference data を通常の回帰 target として扱わず、`datapoints` と `comparisons` を使います。

### LatentKroneckerGP

`train_X` / `train_Y` に加えて、時間・波長・位置などの出力軸 `train_T` を明示的に持ちます。


## 高次元の探索戦略

robotorchan は surrogate model と acquisition function に加えて、acquisition function をどの空間・方法で探索するかを `SearchStrategy` として分離します。

次の例は Quick Start と Factory の例を実行した後の2変数のモデルと `bounds` を使用します。

```python
from botorch.acquisition.analytic import LogExpectedImprovement
from robotorchan.optim import HeSBOStrategy

acq = LogExpectedImprovement(model=model, best_f=train_Y.max())
strategy = HeSBOStrategy(bounds, embedding_dim=1, seed=0)
result = strategy.optimize(acq, q=1)

candidate = result.candidates
acquisition_value = result.acquisition_value
```

利用可能な主な strategy は `OriginalSpaceStrategy`、`RandomSearchStrategy`、`LatentSpaceStrategy`、`REMBOStrategy`、`HeSBOStrategy`、`ALEBOStrategy`、`TuRBOStrategy`、`BAxUSStrategy`、`BAxUSThompsonSamplingStrategy`、`TreeEnsembleSearchStrategy` です。ALEBO 用には full Mahalanobis metric を持つ `ALEBOGP` も提供します。

`SearchResult.candidates` は常に public/original input space の候補を返します。`acquisition_value` は選択された joint q-batch に対する scalar tensor です。TuRBO / BAxUS は stateful strategy のため、目的関数を評価した後に観測値を strategy へ戻します。

詳細、各 strategy の役割、BAxUS の state 更新、benchmark の設計は [`docs/optimization/high_dimensional_search.md`](docs/optimization/high_dimensional_search.md) を参照してください。

既知の入力制約は `CandidateConstraints` で search strategy へ渡せます。`OriginalSpaceStrategy` は線形不等式・等式に加えて BoTorch-native な非線形不等式 `(callable, is_intrapoint)` を扱い、`callable(X) >= 0` を feasible とします。Mixed や embedding / latent strategy では対応範囲が異なるため、詳細な support matrix は上記の高次元探索ガイドを参照してください。

## 設計目標

- **BoTorch-native**: 可能な限り標準の BoTorch / PyTorch object を利用する
- **薄い wrapper**: upstream のモデル挙動を維持し、robotorchan 固有機能だけを追加する
- **Research-friendly**: 新しい獲得関数や最適化手法を試しやすくする
- **Composable**: model / acquisition / objective / transform / optimizer を分離する
- **Tested**: tensor shape、API、数値挙動を自動テストする
- **Clean-room implementation**: 公開アルゴリズム・公開 API を基にゼロから実装する

## 対応環境

- Python >= 3.11
- BoTorch >= 0.18.1, < 0.19
- PyTorch >= 2.4, < 2.16
- 検証対象 Python: 3.11 / 3.12 / 3.13。検証済み環境と制限は [Installation](docs/getting_started/installation.md) を参照してください。


## 開発・引用・ライセンス

- 開発への参加方法: [CONTRIBUTING.md](CONTRIBUTING.md)
- 変更履歴: [CHANGELOG.md](CHANGELOG.md)
- 研究・論文での引用情報: [CITATION.cff](CITATION.cff)
- ライセンス: [BSD-3-Clause](LICENSE)
