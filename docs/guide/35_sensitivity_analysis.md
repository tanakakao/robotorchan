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
