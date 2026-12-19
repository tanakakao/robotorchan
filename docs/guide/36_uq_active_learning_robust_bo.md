# 不確実性を目的とした能動学習とロバストBOの実装ガイド

[理論](../theory/36_uq_active_learning_robust_bo.md)・[Notebook 103](../../examples/notebooks/103_uq_active_learning_robust_bo.ipynb)

## 実装の対応

[active_learning.py](../../src/robotorchan/uq/active_learning.py) の FunctionalVarianceReduction はBoTorch AcquisitionFunctionを継承する。積分点と候補の共同潜在事後共分散を取得し、候補のノイズ付き予測分散で割る。係数は固定bufferとして保持する。q=1かつスカラーGaussian事後に限定する。

smooth_risk_coefficients はprobit平滑化の微分を、sobol_first_order_coefficients は中心化一次推定量のautograd勾配を返す。観測更新後は係数を再計算する。

[scenarios.py](../../src/robotorchan/uncertainty/scenarios.py) の既存摂動生成器と [risk.py](../../src/robotorchan/objectives/risk.py) の既存集約を再利用する。[chance.py](../../src/robotorchan/objectives/chance.py) の ChanceConstraint は最終シナリオ軸を違反割合から許容確率を引いた残差に変換する。

BoTorch InputPerturbation とMC目的関数・制約を組み合わせる場合、固定シナリオを用い、シナリオ軸と意思決定軸を区別する。現在の統合検証はq=1に限定する。既存CVaRは経験分位点以下の標本を平均する規約であり、端数の尾部質量を補間する定義とは異なる。
