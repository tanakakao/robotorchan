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

## 公開APIと選択基準

| API | 用途・戻り値・適用条件 |
| --- | --- |
| `sample_inputs` | 入力分布から MC / QMC の Tensor を生成。QMC は標本数が2のべき乗 |
| `propagate_uncertainty` | 分布または入力 Tensor から周辺モーメントを集計し PropagationResult を返す |
| `quadrature_rule` | Gauss-Hermite / Gauss-Legendre の点と重みを QuadratureRule として生成。直積点数に上限あり |
| `quadrature_propagate` | 求積を利用する伝播。戻り値は PropagationResult |
| `polynomial_chaos` | Hermite / Legendre 多項式への射影。PolynomialChaosResult を返す |
| `analytic_gp_propagate` | Gaussian 入力・変換なしのスカラー RBF GP に限定した解析積分。AnalyticGPResult を返す |
| `threshold_probability` | 閾値イベントの確率推定。RiskResult を返す。区間の意味は推定法に依存 |
| `assemble_inputs` | 可変座標の Tensor と固定座標から元の入力空間を構成 |

目的指向型能動学習の公開APIは [第36章](36_uq_active_learning_robust_bo.md) を参照してください。

## 利用方法

[UQ・感度分析のQuickstart](../getting_started/uq_sensitivity.md) では、解析値との比較、
学習済みGPの入力由来分散・条件付き事後分散の分解、規格超過確率の推定を実行します。
より詳細な実行例は冒頭のNotebook 101を参照してください。

## 製造プロセスへの適用

Notebook 101 の合成公差設計では、温度・圧力の偏差分布を定義し、二次応答の平均・分散を多項式カオスと求積で照合する。規格超過確率は独立MCで評価し、Wilson区間を併記する。公差を変更した場合は入力分布を変更する。実測データによるモデル校正や公差費用の評価は別途必要である。

## モデル横断の利用条件

局所時系列GP、時系列SVGP、状態空間Matérn GP、PhysicsMean付きGP、混合変数GP、マルチフィデリティGPの周辺モーメントを共通APIで検証した。カテゴリ・フィデリティの固定には assemble_inputs を利用する。ランダム時刻の周辺分散と軌道平均の分散は異なり、後者は同時事後共分散 K に対して重み w の二次形式 w^T K w を計算する。

## 希少事象の推定精度と区間

[保存済み比較結果](../../benchmarks/uq/reliability-results.json) は標準正規分布の上側確率を4096標本・32シードで推定した結果である。閾値4（真値約3.17e-5）では通常MCの32回中28回がゼロ推定となり、RMSEは8.08e-5であった。平均4の正規提案分布を用いた重要度サンプリングではRMSEが1.13e-6、95%区間の経験被覆率は29/32となった。一方、閾値2に対する平均6の提案ではRMSEが0.0309（真値0.02275）、経験被覆率は19/32であり、過度なシフトは悪化を招いた。全重みに対するESSと故障事象の推定精度は別の診断量である。提案選択、区間の妥当性や実機故障確率の校正を保証するものではない。
