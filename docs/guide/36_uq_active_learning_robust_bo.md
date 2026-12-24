# 不確実性を目的とした能動学習とロバストBOの実装ガイド

[理論](../theory/36_uq_active_learning_robust_bo.md)・[Notebook 103](../../examples/notebooks/103_uq_active_learning_robust_bo.ipynb)

## 実装の対応

[active_learning.py](../../src/robotorchan/uq/active_learning.py) の FunctionalVarianceReduction はBoTorch AcquisitionFunctionを継承する。積分点と候補の共同潜在事後共分散を取得し、候補のノイズ付き予測分散で割る。係数は固定bufferとして保持する。q=1かつスカラーGaussian事後に限定する。

smooth_risk_coefficients はprobit平滑化の微分を、sobol_first_order_coefficients は中心化一次推定量のautograd勾配を返す。観測更新後は係数を再計算する。

[scenarios.py](../../src/robotorchan/uncertainty/scenarios.py) の既存摂動生成器と [risk.py](../../src/robotorchan/objectives/risk.py) の既存集約を再利用する。[chance.py](../../src/robotorchan/objectives/chance.py) の ChanceConstraint は最終シナリオ軸を違反割合から許容確率を引いた残差に変換する。

BoTorch InputPerturbation とMC目的関数・制約を組み合わせる場合、固定シナリオを用い、シナリオ軸と意思決定軸を区別する。標準 constraints 引数との統合検証は q=1 に限定する。q=2 ではシナリオ展開後の候補軸と集約後の設計軸が異なるため、設計ごとに改善量と平滑化充足度を乗算する GenericMCObjective を用い、best_f=0 の qEI で集約する方式を検証した。これは標準 constraints 引数の一般的な対応を意味しない。既存CVaRは経験分位点以下の標本を平均する規約であり、端数の尾部質量を補間する定義とは異なる。

## 公開API

| API | 役割 |
| --- | --- |
| `FunctionalVarianceReduction` | 固定係数の線形汎関数の一段階分散削減。BoTorch の AcquisitionFunction として q=1 で利用 |
| `smooth_risk_coefficients` | 等重みの probit 平滑化超過確率の線形化係数 Tensor |
| `sobol_first_order_coefficients` | 共通 pick-freeze 設計の A、B、混合応答の順で連結した一次 Sobol 推定量の勾配 Tensor |

係数は現在の事後平均で計算し、観測追加後に再計算します。非線形汎関数については局所近似です。

## 逐次実験の結果

[保存済み比較結果](../../benchmarks/uq/sequential-results.json) は8シードの合成問題での結果である。リスク推定の最終平均絶対誤差は目的指向型0.01679、分散最大化0.01729、ランダム0.01966。Sobol推定ではそれぞれ0.03822、0.04049、0.09318。確率制約付きBOの最良実行可能値は0.695、通常制約付きBOは0.6475、ランダムは0.6175。平均違反回数はそれぞれ2.875、3、1.375。固定ハイパーパラメータと有限候補集合での比較であり、有意差や安全探索を保証しない。

## Notebookでの逐次利用

Notebook 103では規格超過確率の推定を目的に観測追加と線形化係数の更新を3回繰り返す。別の例では native qLogExpectedImprovement と InputPerturbation を用いた q=1 の確率制約付きBOを3回実行する。候補選択時に利用するのは観測点の応答とGP事後分布のみであり、終了後に合成応答の独立MCで違反率とWilson区間を評価する。実機の安全認証、複数候補の同時区間、ハイパーパラメータ再学習の性能検証は対象外である。
