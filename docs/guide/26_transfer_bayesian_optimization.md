# Transfer Bayesian Optimization：理論と実装の対応


[理論章](../theory/26_transfer_bayesian_optimization.md)で扱うWarm-start、
RGPE、TAFの処理経路を説明する。使用コードと実験結果はNotebookに集約する。

RGPE・TAFの逐次候補生成では、通常の混合最適化と同様に `categorical_values` だけでカテゴリ列と許容値を指定できます。既存の `cat_dims` と `fixed_features_list` の組合せも維持し、カテゴリ間の組合せ制限がある場合は明示的な割当を使います。両方式の同時指定は拒否します。自動列挙には既存の組合せ数上限を適用します。

## 実装の対応表

| 理論上の役割 | robotorchan実装 | BoTorchとの関係 |
| --- | --- | --- |
| Warm-start初期点選択 | `optim.transfer.warm_start.select_warm_start_points` | ソース観測点の選択とBoTorch Sobol補完 |
| RGPEランキング重み | `optim.transfer.rgpe.rgpe_weights` | ソースとターゲットの損失比較を独自実装 |
| ターゲットLOO | `optim.transfer.loo.target_loo_predictions` | `SingleTaskGP`を分割ごとに再学習 |
| RGPE予測分布 | `optim.transfer.rgpe_model.RGPEModel` | BoTorch `Model`のposteriorを実装 |
| RGPE逐次候補 | `optim.transfer.rgpe_sequential.propose_rgpe_candidate` | BoTorch EIと`optimize_acqf` |
| TAF獲得関数 | `optim.transfer.taf.TransferAcquisitionFunction` | BoTorch `AnalyticAcquisitionFunction`を継承 |
| Joint TAF獲得関数 | `optim.transfer.taf_joint.qTransferAcquisitionFunction` | BoTorch MC qEIとソース平均改善量の結合 |
| TAF逐次候補 | `optim.transfer.taf_sequential.propose_taf_candidate` | `SingleTaskGP`学習と`optimize_acqf` |

## Warm-startの内部経路

`select_warm_start_points`はソース観測またはモデルの予測に基づいて
ターゲットの初期評価候補を選択し、不足分をSobol点で補う。
ソースの目的値はターゲット観測として流用せず、候補点をターゲットで評価する。

## RGPEの内部経路

ターゲット観測からGPを学習し、LOO予測を生成する。
`rgpe_weights`はソースモデルの順位損失とターゲットのLOO順位損失を
比較して重みを求める。`RGPEModel`は各posteriorの平均・共分散と
モデル間の平均差から、モーメント整合したGaussian posteriorを返す。
このposteriorをEIに渡し、BoTorchの候補最適化を利用する。

## TAFの内部経路

`TransferAcquisitionFunction`はターゲットモデルのEIと、
ソースモデルのposterior meanから計算する正の改善量を加重和にする。
重みは呼び出し側が明示的に指定し、内部でRGPE重みを自動推定しない。
`propose_taf_candidate`はターゲットGPを毎回再学習し、
獲得関数最適化によって1点を返す。

## 実装上の境界

- 逐次関数は**目的関数を評価しない**。新しい観測の追加は呼び出し側が行う。
- 対象は連続変数・Mixed変数（カテゴリは `cat_dims` と `fixed_features_list` を併用）・単目的。
- `q=1` は従来の解析的EI、`q>1` は `batch_strategy="sequential"`（既定）または `"joint"`。
- Mixedの候補最適化はBoTorch `optimize_acqf_mixed` に委譲する。
- RGPEではLOOモデルの繰り返し学習に計算コストがかかる。
- TAFは固定重みのため、負の転移を自動検知・抑制するとは限らない。
- 性能の比較は`examples/benchmarks/transfer_bo.py`で行う。

## Mixedとバッチ候補の処理経路

両候補提案関数は、カテゴリ列を `cat_dims` で指定し、
探索対象のカテゴリ割当を `fixed_features_list` に列挙する。
ターゲットモデルには `MixedSingleTaskGP` を用いる。
ソースモデルは同じ入力表現と出力次元を持つ必要がある。

| `batch_strategy` | `q` | 獲得関数 | 最適化 |
| --- | --- | --- | --- |
| `sequential` | 1 | RGPE: EI / TAF: analytic TAF | `optimize_acqf(_mixed)` |
| `sequential` | 2以上 | 1点ずつ解析的獲得関数、ターゲットGPを平均値fantasyで条件付け | `q=1` を繰り返す |
| `joint` | 2以上 | RGPE: ensemble posteriorのMC qEI / TAF: target MC qEI + source meanの最大改善量 | `q>1` を同時最適化 |

Sequentialのfantasyは**未評価の仮想観測**であり、実際の評価値ではない。
RGPE重みとTAFの指定重みは、バッチ内で固定する。
Joint TAFのソース項は決定論的な平均改善量で、ソースの予測分布をサンプリングしない。
Joint RGPEのMC qEIはモーメント整合したGaussian posteriorを使う近似である。

実行可能な例は `examples/notebooks/52_transfer_bayesian_optimization.ipynb` に置く。

## 対応マトリクス

| 手法 | Continuous | Mixed | q=1 | Sequential q>1 | Joint q>1 |
| --- | --- | --- | --- | --- | --- |
| Warm-start初期点選択 | 対応 | 対応 | 初期点1点 | 複数初期点選択（BOの逐次greedyとは異なる） | 非該当 |
| RGPE候補提案 | 対応 | 対応 | 解析的EI | posterior mean fantasyによるgreedy | moment-matched ensemble MC qEI |
| TAF候補提案 | 対応 | 対応 | 解析的TAF | posterior mean fantasyによるgreedy | target MC qEI + source mean最大改善量 |

- **Continuous**: BoTorch `optimize_acqf`。
- **Mixed**: `cat_dims` と `fixed_features_list` を併用し、
  BoTorch `optimize_acqf_mixed` を利用する。Warm-startでは
  `fixed_features_list` を用いる。
- **q=1**: `batch_strategy="joint"` を指定しても従来の解析的獲得関数を使う。
- **Sequential q>1**: 1点ずつ提案し、ターゲットGPを事後平均の仮想観測で条件付ける。
  ソースモデルと転移重みはバッチ内で固定する。
- **Joint q>1**: 同時最適化。RGPEはアンサンブルの近似Gaussian posterior、
  TAFはターゲットのMC qEIとソースの決定論的平均改善量を利用する。

## 公開エントリーポイント

| 目的 | エントリーポイント |
| --- | --- |
| 初期点選択 | `optim.transfer.warm_start.select_warm_start_points` |
| RGPE重み | `optim.transfer.rgpe.rgpe_weights` |
| RGPE候補 | `optim.transfer.rgpe_sequential.propose_rgpe_candidate` |
| TAF候補 | `optim.transfer.taf_sequential.propose_taf_candidate` |
| Joint TAF獲得関数 | `optim.transfer.taf_joint.qTransferAcquisitionFunction` |

## 検証範囲と残る制限

- RGPE・TAFのContinuous q=1、Mixed q=1、Continuous q=2、
  Mixed q=2について、既存の焦点を絞ったテストがある。
- Mixed × q=2の既存テストは最適化器を置き換えた結合テストであり、
  **実最適化の性能・数値安定性を保証するものではない**。
- 対象はスカラー出力の単目的最適化。多目的・多出力転移BOは対象外。
- RGPEのランキング重み推定にはターゲットLOOの再学習コストがかかる。
- TAFの重みは明示指定で、負の転移を自動的に排除しない。
- Mixedのカテゴリは許可された割当を指定する必要がある。
- 候補提案は目的関数を評価しない。評価・観測追加は利用者の責任。
- Joint TAFのソース項は確率的qEIではなく平均値による近似。
- バッチ内の候補重複回避を一般的に保証するAPIではない。
