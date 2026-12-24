# Quickstart

このページでは robotorchan の共通モデル API を最小構成で確認します。

## Exact GP の最小例

```python
import torch
from robotorchan.models import SingleTaskGP

train_X = torch.rand(20, 2, dtype=torch.double)
train_Y = torch.sin(2 * torch.pi * train_X[:, :1]) + 0.2 * train_X[:, 1:2]

model = SingleTaskGP(train_X=train_X, train_Y=train_Y)
model.fit()

test_X = torch.rand(5, 2, dtype=train_X.dtype)
posterior = model.posterior(test_X)

print(posterior.mean)
print(posterior.variance)
```

## 次の実験条件を提案する（単目的 BO）

上の学習済みモデルを使い、最大化する次の候補を2点提案します。
モデルと獲得関数の種類が決まっている場合は直接呼び出します。

```python
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from robotorchan.optim import optimize_acqf

bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=train_X.dtype)
acquisition = qLogExpectedImprovement(
    model=model,
    best_f=train_Y.max(),
    sampler=SobolQMCNormalSampler(sample_shape=torch.Size([64]), seed=17),
)
candidates, score = optimize_acqf(
    acquisition, bounds, q=2, optimizer="botorch", num_restarts=5, raw_samples=64
)
print(candidates)  # (2, 2): 2候補 × 2変数
print(score)  # joint q-batch の獲得関数値
```

これは既知の評価済み最大値を基準とする例です。観測ノイズが重要な場合は
BoTorch の qLogNoisyExpectedImprovement と適切な baseline を検討してください。
候補を実験で評価した後は、その観測を学習データへ追加してモデルを再学習します。
試行管理まで自動化したい場合は Study を利用できます。

## 用途から入口を選ぶ

ここでの区分は利用経路の目安であり、公開APIの安定性や理論の成熟度を
一律に保証するものではありません。

| 目的 | 推奨する入口 | 次に読む資料 |
|---|---|---|
| GP 学習・予測 | モデルの直接生成、対応する fit、posterior | [モデルガイド](../models.md) |
| 単目的・多目的 BO、能動学習 | モデルと獲得関数の直接生成、optimize_acqf | [Optimization guides](../optimization/README.md) |
| 連続・整数・カテゴリの混在 | optimize_acqf の離散指定、または型付き Study | [混合変数](../optimization/mixed-variable-space.md) |
| 反復実験・履歴管理 | create_study、ask / tell（スカラー目的） | [Study 実行例](../../benchmarks/notebooks/unified_study.ipynb) |
| 設定ファイル・手法比較 | create_model / create_acquisition、公開名の検索 | [Factory / Capability](../capability_workflow.md) |
| 予測・候補・探索履歴を可視化 | `plot_posterior`、`plot_acquisition` など（optional extra） | [可視化](../guide/visualization.md) |
| 時系列予測・動的探索 | 時系列モデル、予測関数、時刻付きoptimizer | [時系列予測](../guide/temporal_forecasting.md)・[Dynamic BO](../guide/dynamic_bo.md) |
| 物理知識を利用 | 物理平均・残差・カーネルと対応するGP | [Physics-informed](../guide/physics_informed_foundation.md) |
| 実験計画 | 情報利得・Gaussian optimal design・EVSIと対応optimizer | [実験計画](../guide/acquisition/09_active_learning.md) |
| UQ・感度分析 | `robotorchan.uq`、`robotorchan.sensitivity` | [UQ](../guide/34_uncertainty_quantification.md)・[感度分析](../guide/35_sensitivity_analysis.md) |
| 設定からの構成・検証 | `robotorchan.configuration` の対応descriptor | [Capability-aware workflow](../capability_workflow.md) |
| 特殊な問題・状態付き探索 | 対応する専用 builder、strategy、専用 optimizer | [Optimization guides](../optimization/README.md) |

標準操作のために Factory や ProblemSpec を必ず使う必要はありません。
一方、モデルごとに異なる学習方式や専門的な獲得関数の入力契約は維持されます。
互換性の判定は実行保証や性能ランキングではありません。

## 共通 API

多くの supervised wrapper は、BoTorch のモデル API を維持しながら次を提供します。

```python
model.raw_train_X
model.raw_train_Y
model.raw_train_Yvar
model.raw_data
model.raw_data_names
model.supports_fit
model.supports_mll
model.make_mll()  # 対応モデルのみ
```

`raw_*` はコンストラクタに渡された training data のスナップショットです。
`condition_on_observations()` や `fantasize()` 後の現在状態ではありません。
現在の学習状態には BoTorch の `train_inputs` / `train_targets` を使用します。

## 学習方法はモデルによって異なる

`make_mll()` を利用できる Exact GP では通常
`fit_gpytorch_mll(model.make_mll())` を利用できます。一方で、Variational GP、
Fully Bayesian SAAS、Pairwise GP などは学習方法や入力表現が異なります。

特殊なモデルを利用するときは [モデルガイド](../models.md) と対応する
[Notebook](../../examples/README.md) を確認してください。

## モデル学習から候補生成まで

2出力GPとBoTorch標準のSampler・Objective・獲得関数をつなぐ
[Unified API workflow](../optimization/unified-api-workflow.md) と、
実行可能な [Python例](../../examples/unified_api_workflow.py) を参照してください。

## 次に読むもの

問題設定からモデルを選ぶ場合は [Model selection](model_selection.md)、
数式や統計的仮定を確認する場合は [Theory](../theory/README.md) に進んでください。
