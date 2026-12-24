# 感度分析の実装ガイド

[理論](../theory/35_sensitivity_analysis.md)・[Notebook 102](../../examples/notebooks/102_sensitivity_analysis.ipynb)

## 実装の対応

- [local.py](../../src/robotorchan/sensitivity/local.py)：autogradまたは中心差分を使い、元の入力座標で微分する。離散座標はdimsで除外する。
- [sobol.py](../../src/robotorchan/sensitivity/sobol.py)：共同MC/QMC設計からA/B行列を生成し、中心化Saltelli一次推定量とJansen全効果推定量を計算する。
- [morris.py](../../src/robotorchan/sensitivity/morris.py)：正規化された格子上の一変数ずつの軌跡を評価する。
- [posterior.py](../../src/robotorchan/sensitivity/posterior.py)：重複点を除いた共同事後分布から標本を生成し、各標本のSobol指標を計算する。共同点数に上限がある。
- [shapley.py](../../src/robotorchan/sensitivity/shapley.py)：部分集合を列挙し、独立入力またはGaussian条件付き標本から寄与を推定する。
- [distribution.py](../../src/robotorchan/sensitivity/distribution.py)：経験CDFによるPAWNとRBFカーネルによるHSIC。

モデル予測はBoTorchに委譲する。感度推定は独自実装であり、有限標本の負の推定値を暗黙に切り詰めない。Sobolの独立入力条件とShapleyの対応分布を混同しない。

## 公開APIと選択基準

| API | 用途・戻り値・適用条件 |
| --- | --- |
| `local_sensitivity` | 指定点での微分 Tensor。連続座標を対象とし、カテゴリは除外 |
| `dgsm` | 微分二乗の期待値。DGSMResult を返す。分散寄与率ではない |
| `sobol_indices` | 独立入力での一次・全効果分散寄与。SobolResult を返す |
| `morris_indices` | 連続独立一様入力のスクリーニング。MorrisResult を返す |
| `posterior_sobol_indices` | GP の共同事後標本から Sobol 指標の不確実性を推定。PosteriorSobolResult を返す |
| `shapley_effects` | 独立入力または対応する相関 Gaussian 入力での分散配分。ShapleyResult を返す |
| `pawn_indices` | 条件付き応答分布と周辺分布の経験CDFの差。PAWNResult を返す |
| `hsic_indices` | RBF カーネルによる周辺依存性。HSICResult を返す |

局所微分、分散寄与、分布差、依存性は別の指標です。数値を同じ尺度の重要度として比較しません。

## 利用方法

[UQ・感度分析のQuickstart](../getting_started/uq_sensitivity.md) では、解析値との比較、
局所微分・DGSM・Sobol指標と学習済みGPへの適用を実行します。
より詳細な実行例は冒頭のNotebook 102を参照してください。

## 指標の選択と解釈

Notebook 102 では独立入力の交互作用を一次・全効果Sobol指標で比較する。相関0.8の標準Gaussian入力で応答が第一座標のみの場合、Shapley効果の解析値は (0.68, 0.32) となる。第二座標の寄与は相関による情報であり、介入効果ではない。GP事後感度の箱ひげ図は共同事後標本から計算し、積分誤差の標準誤差を別途表示する。有限標本の推定値は負になることがある。

## 参照問題による定量検証

[独立入力の比較結果](../../benchmarks/uq/reference-results.json) ではIshigami関数について3シードで比較した。N=4096の一次・全効果平均絶対誤差はMCで0.01215・0.00800、QMCで0.00356・0.000286、SALibで0.000593・0.000307。SALibの計測時間はブートストラップ込みであるため、直接の速度優位性は主張しない。

[事後感度の比較結果](../../benchmarks/uq/reliability-results.json) では独立標準Gaussian係数の線形ランダム関数を用い、真の一次・全効果分布をBeta(1/2, 1/2)とした。16シード・512経路・4積分反復で、N=32から128へ増やすと一次指標の平均積分標準誤差は0.01257から0.00214に低下し、平均事後標準偏差は約0.35でほぼ一定であった。名目95%区間に含まれる解析的事後確率質量は0.913から0.949へ近づいた。これは特定の解析参照モデルでの事後確率質量であり、一般GPの頻度論的被覆保証ではない。
