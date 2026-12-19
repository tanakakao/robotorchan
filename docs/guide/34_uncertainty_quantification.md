# 不確実性定量化の実装ガイド

[理論](../theory/34_uncertainty_quantification.md)・[Notebook 101](../../examples/notebooks/101_uncertainty_quantification.ipynb)

## 実装の対応

- [propagation.py](../../src/robotorchan/uq/propagation.py)：入力分布からMC/QMC点を生成し、BoTorchのposteriorまたは決定論的関数を評価する。条件付き分散と入力由来分散を分離する。
- [quadrature.py](../../src/robotorchan/uq/quadrature.py)：Jacobi行列の固有分解から積分点と重みを構成し、既存の伝播処理へ渡す。
- [polynomial_chaos.py](../../src/robotorchan/uq/polynomial_chaos.py)：Hermite・Legendre基底への重み付き射影。
- [analytic_gp.py](../../src/robotorchan/uq/analytic_gp.py)：Gaussian入力と限定されたRBF GPの解析積分。変換付きモデルなどは対象外。
- [reliability.py](../../src/robotorchan/uq/reliability.py)：厳密な閾値イベント、Gaussian周辺予測確率、通常の重要度サンプリング。Wilson区間は二値独立MCに限定する。
- [structured.py](../../src/robotorchan/uq/structured.py)：固定座標を明示してシナリオを組み立てる。

予測はBoTorchへ委譲し、入力積分と統計量の集約は独自実装する。予測分位点はGaussian周辺混合分布であり、同時軌跡の分位点ではない。
