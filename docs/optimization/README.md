# Optimization guides

surrogate model とは独立した candidate search / optimization の利用者向けガイドです。

- [Unified API workflow](unified-api-workflow.md): GP学習からBoTorch獲得関数・Optimizerまでの実行可能な接続例
- [Standard acquisition functions](standard_acquisition.md): single-objective BO の推奨獲得関数とBoTorch直接利用方針
- [Thompson sampling](thompson_sampling.md): finite candidate set向けposterior samplingと連続探索との責務分離
- [Regression active learning](regression_active_learning.md): posterior uncertaintyとintegrated variance reduction
- [Level-set and boundary learning](level_set_learning.md): qStraddleと境界推定
- [Information-theoretic acquisitions](information_theoretic.md): MES、GIBBON、Randomized qStraddle
- [Lookahead acquisitions](lookahead.md): Knowledge Gradientとmulti-step lookahead
- [Multi-objective acquisitions](multiobjective.md): qLogEHVI、qLogNEHVI、qLogNParEGO
- [Multi-fidelity and cost-aware acquisitions](multifidelity-cost-aware.md): MF-KGとcost-aware utility
- [Expected Predictive Information Gain](epig.md): 予測指向の回帰Active Learning
- [qBoundaryVariance](boundary-variance.md): robotorchan固有の境界探索ヒューリスティック
- [Acquisition integration](../../docs-internal/contracts/optimization/acquisition-integration.md): 対応範囲と制約
- [Mixed one-shot optimization](mixed-one-shot-optimization.md): qKG / qMFKG のmixed候補最適化境界
- [High-dimensional search](high_dimensional_search.md): Original space、Random Search、latent search、REMBO、HeSBO、ALEBO、TuRBO、BAxUS
- [TuRBO](turbo.md): stateful trust-region strategy の詳細
- [Optimizer architecture](../../docs-internal/architecture/optimization/optimizer-architecture.md): search strategy、backend、dispatch の責務境界
- [Public optimizer API](public-optimizer-api.md): named backend と structured variable space の利用方法
- [Candidate constraint support matrix](constraint-support-matrix.md): optimizer別の線形・非線形・Mixed・q-batch対応表
- [Constraint handling metadata](../../docs-internal/contracts/optimization/constraint-handling-metadata.md): backend ごとの制約処理 semantics
- [Candidate constraints](candidate-constraints.md): backend別の制約適用方式と実行可能性の注意点
- [Capability runtime contract](../../docs-internal/contracts/optimization/capability-runtime-contract.md): optimizer capability registryとdispatch検証
- [Cross-cutting optimizer behavior](../../docs-internal/verification/optimization/cross-cutting-behavior.md): q-batch、sequential、fixed features
- [Batch / Async / Fantasization](../../docs-internal/contracts/optimization/batch-async-fantasization.md): pending pointsとfantasy軸の契約
- [Nonlinear candidate constraints](nonlinear-candidate-constraints.md): X-space nonlinear制約、intra/inter、初期条件、対応範囲
- [Acquisition initialization](initialization.md): restart、q、constraints、one-shot、
  embedded search の初期条件契約
- [Initialization compatibility](../../docs-internal/verification/optimization/initialization-compatibility.md): Acquisition × Optimizer ×
  Initialization の最終互換表

## 問題に応じた公開 API の選択

通常の獲得関数最適化には `robotorchan.optim.optimize_acqf` を使用します。
BoTorch の標準 optimizer を直接使うこともできます。
次の表は入力や出力の契約が異なる場合に選ぶ専門的な入口であり、
単一の dispatcher にすべてを登録するための一覧ではありません。

| 問題・目的 | 入口 | 注意点・利用ガイド |
| --- | --- | --- |
| 標準 BO・回帰 AL | optimize_acqf | スカラー獲得関数を最大化。[Unified workflow](unified-api-workflow.md) |
| 多目的 BO | BoTorch の多目的獲得関数と対応 optimizer | EHVI 系のスカラー utility とベクトル最適化を区別。[多目的](multiobjective.md) |
| 混合変数 | optimize_acqf の離散指定、MixedVariableSpace | モデルのカテゴリ列とは別に合法値を定義。[混合変数](mixed-variable-space.md) |
| 既知の入力制約 | CandidateConstraints と対応 optimizer | 未知の出力制約は acquisition 側。[制約](constraint-support-matrix.md) |
| 高次元・局所探索 | REMBOStrategy、ALEBOStrategy、TuRBOStrategy など | 探索座標・状態の管理が必要。[高次元](high_dimensional_search.md) |
| 混合 one-shot KG | optimize_mixed_one_shot_acqf | 補助 fantasy 点と実験候補を区別。[Mixed one-shot](mixed-one-shot-optimization.md) |
| 費用・多忠実度 | 対応する cost-aware acquisition と optimizer | 評価費用・fidelity の指定が必要。[多忠実度](multifidelity-cost-aware.md) |
| 部分観測 | optimize_acqf_decoupled | 候補に加えて評価マスクを返す。[Decoupled](../guide/33_decoupled_bayesian_optimization.md) |
| 安全探索 | optimize_safe_acqf、SafeBOWorkflow | 安全集合の判定・状態管理。[Safe BO](safe_bayesian_optimization.md) |
| 組合せ探索 | HammingLocalSearchStrategy、propose_bocs_candidate、propose_combo_candidate | 離散領域・モデル固有の契約を確認。[Combinatorial](../guide/27_combinatorial_bayesian_optimization.md) |
| 選好・転移 | 対応するモデル・獲得関数を直接構成 | 比較観測や過去タスクを明示。[選好](../models/preference.md)・[転移](../guide/26_transfer_bayesian_optimization.md) |
| 文脈付き探索 | ContextualOptimizer | 文脈と操作可能な変数を区別。[Contextual](../guide/29_contextual_bayesian_optimization.md) |
| 因果探索 | 介入を扱う専用 workflow | 観測条件と介入を区別。[Causal](../guide/28_causal_bayesian_optimization.md) |
| 時間依存探索 | optimize_acqf_at_time、run_dynamic_bo | 候補の評価時刻と学習時刻を区別。[Dynamic BO](../guide/dynamic_bo.md) |
| 物理知識を使う探索 | 物理コンポーネントと対応モデル・獲得関数 | 通常の optimizer を再利用可能な場合はそのまま使う。[Physics-informed](../guide/physics_informed_foundation.md) |
| ベイズ実験計画 | 対応する情報利得・Gaussian optimal design・EVSI獲得関数とoptimizer | 観測モデル・事前分布・効用を指定し、微分可能性・q-batch・制約の対応を確認。[実験計画](../guide/acquisition/09_active_learning.md) |
| UQを目的とするAL | `robotorchan.uq.FunctionalVarianceReduction` など | 入力分布と推定対象を区別。[UQ AL](../guide/36_uq_active_learning_robust_bo.md) |
| 分類 AL | 分類モデルと対応する確率・情報量 acquisition | 潜在関数とラベル確率の契約を確認。[分類 AL](../guide/acquisition/13_classification_active_learning.md) |

クラスや関数が分かっている場合、直接生成・実行する経路を優先します。
設定や比較実験で名前による選択が必要な場合のみ、create_optimizer や
create_search_strategy などの Factory を利用します。
Strategy の状態型、制約型、capability metadata、補助関数は、
通常の候補生成を行うためにすべて必要なわけではありません。
各専門 API の対応範囲は個別のガイド・シグネチャ・検証を確認してください。

## 追加の探索ワークフロー

最近追加された探索ワークフローは、通常の surrogate model・acquisition function・
candidate optimizer と役割を区別して利用してください。公開 API の存在だけで
すべての Mixed / q-batch / constraint の組合せが動作するとは限りません。

- **Safe BO**: [Safe Bayesian Optimization](safe_bayesian_optimization.md) — 安全出力制約と候補選択を分離
- **TuRBO-m**: [Multi trust region](turbo-m.md) — 複数 trust region の状態管理
- **Combinatorial BO**: `HammingLocalSearchStrategy`、`DiscreteTrustRegionStrategy`、`propose_bocs_candidate`、`propose_combo_candidate` などを `robotorchan.optim` から公開。[実装ガイド](../guide/27_combinatorial_bayesian_optimization.md) / [Notebook](../../examples/notebooks/53_combinatorial_bayesian_optimization.ipynb)
- **Preference BO**: `PairwiseGP` / `MixedPairwiseGP` は `robotorchan.models` の公開モデル。通常の回帰 target と比較データを混同しない。[モデルガイド](../models/preference.md) / [Mixed Notebook](../../examples/notebooks/25_mixed_preference_bo.ipynb)
- **Transfer BO**: 過去タスク情報を使う探索。[実装ガイド](../guide/26_transfer_bayesian_optimization.md) / [Notebook](../../examples/notebooks/52_transfer_bayesian_optimization.ipynb)
- **Cost-aware / Multi-Fidelity BO**: fidelity・評価コスト・予算を使う探索。[ガイド](multifidelity-cost-aware.md) / [予算管理](cost-budget.md) / [Notebook](../../examples/notebooks/49_multifidelity_cost_aware.ipynb)

- **Decoupled BO**: 設計点と評価マスクを同時選択する `optimize_acqf_decoupled`。[理論](../theory/33_decoupled_bayesian_optimization.md) / [実装ガイド](../guide/33_decoupled_bayesian_optimization.md) / [Notebook](../../examples/notebooks/65_decoupled_bo_basics.ipynb)

候補最適化の対応可否は [Public optimizer API](public-optimizer-api.md)、
[Candidate constraint support matrix](constraint-support-matrix.md)、
[Candidate constraints](candidate-constraints.md) を正とします。

高次元 surrogate の選択は [High-dimensional models](../models/high_dimensional.md) を参照してください。

## Heterogeneous end-to-end validation

回帰・分類・制約・多目的を組み合わせた検証資料は、用途別に次の文書を参照してください。

- **問題と意味付け**: [Synthetic benchmark](../benchmarks/heterogeneous-e2e-benchmark.md)、[Semantic and acquisition composition validation](../../.github/project-records/heterogeneous-e2e/heterogeneous-e2e-acquisition-composition.md)
- **単目的・回帰**: [Single-objective validation](../../.github/project-records/heterogeneous-e2e/heterogeneous-e2e-acquisition-composition.md)、[Regression](../../.github/project-records/heterogeneous-e2e/heterogeneous-e2e-regression.md)
- **分類・制約**: [Classification](../../.github/project-records/heterogeneous-e2e/heterogeneous-e2e-classification.md)、[Classification and mixed outcome constraints](../../.github/project-records/heterogeneous-e2e/heterogeneous-e2e-classification-constrained.md)
- **多目的・確率目的**: [Multi-objective and classification-constrained multi-objective](../../.github/project-records/heterogeneous-e2e/heterogeneous-e2e-multiobjective.md)、[Probability objective benchmark and E2E validation](../benchmarks/probability_objectives.md)
- **実行・基準手法**: [Closed-loop](../benchmarks/heterogeneous-e2e-closed-loop.md)、[Baselines and multi-seed](../benchmarks/heterogeneous-e2e-multiseed.md)、[Runtime compatibility](../../.github/project-records/heterogeneous-e2e/heterogeneous-e2e-runtime-compatibility.md)
- **検証と制限**: [Edge failures](../../.github/project-records/heterogeneous-e2e/heterogeneous-e2e-edge-failures.md)、[Verification](../../.github/project-records/heterogeneous-e2e/heterogeneous-e2e-verification.md)、[Benchmark report generator](../../.github/project-records/benchmarks/heterogeneous-e2e-benchmark-report.md)

これらは機能・契約・検証範囲の記録です。レポート生成コードや限定的なテストの存在を、包括的な性能実証またはリリース認定と解釈しないでください。比較実験の共通条件は [Benchmark guides](../benchmarks/README.md) を参照してください。

## Theory / status navigation

獲得関数の数式・仮定・手法間の関係は [Acquisition Function Theory](../theory/acquisition/README.md) に分離しています。問題設定から手法を選ぶ場合は [Acquisition Selection Guide](../theory/acquisition/12_selection_guide.md) を入口にしてください。

現在の robotorchan / BoTorch integration と明示的な制約は [Acquisition integration](../../docs-internal/contracts/optimization/acquisition-integration.md) を正とします。Theory に掲載されていること自体は robotorchan 固有実装を意味しません。
