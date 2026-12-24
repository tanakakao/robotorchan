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

## 最小例：入力分布から応答の平均・分散・規格超過確率を求める

独立な一様入力 $X_1,X_2\sim U(0,1)$ と線形応答 $f(X)=2X_1+X_2$ を使います。
解析値は平均 $1.5$、分散 $5/12$、閾値 $1.5$ の厳密な上側超過確率は $0.5$ です。
入力分布を明示し、QMC、低次元のガウス求積、独立MCによるリスク推定を比較します。

```python
import torch
from torch.distributions import Uniform
from robotorchan.uq import propagate_uncertainty, quadrature_propagate, threshold_probability

low = torch.tensor(0.0, dtype=torch.double)
high = low.new_tensor(1.0)
input_law = [Uniform(low, high), Uniform(low, high)]

def response(X):
    return 2 * X[:, 0] + X[:, 1]

qmc = propagate_uncertainty(response, input_law, n_samples=1024, method="qmc", seed=17)
quadrature = quadrature_propagate(response, input_law, order=4)
risk = threshold_probability(response, input_law, threshold=1.5, n_samples=4096, seed=17)

print(qmc.mean, qmc.variance)
print(quadrature.mean, quadrature.variance)
print(risk.probability, risk.confidence_interval)
```

QMCでは標本数を2のべき乗にします。求積はこの多項式の二次モーメントまで
丸め誤差を除いて正確に積分しますが、次元数 $d$ に対して `order**d` 点が必要です。
`threshold_probability` はQMCではなく独立MCを使い、決定論的な二値事象ではWilson区間を返します。
通常のMCで推定した区間であり、単一QMC点列の誤差やモデルの信用区間ではありません。

## 学習済みGPで予測不確実性を含める

同じ入力分布を探索範囲とは独立に定義し、GPの事後平均だけの伝播と、
潜在応答の条件付き事後分散を加えた伝播を比較します。

```python
import torch
from torch.distributions import Uniform
from robotorchan.models import SingleTaskGP
from robotorchan.uq import propagate_uncertainty

grid = torch.linspace(0.0, 1.0, 3, dtype=torch.double)
train_X = torch.cartesian_prod(grid, grid)
train_Y = (2 * train_X[:, 0] + train_X[:, 1]).unsqueeze(-1)
model = SingleTaskGP(train_X, train_Y)
model.fit(optimizer_kwargs={"options": {"maxiter": 10}})
model.eval()

input_law = [Uniform(grid[0], grid[-1]), Uniform(grid[0], grid[-1])]
input_only = propagate_uncertainty(model, input_law, n_samples=64, seed=17)
predictive = propagate_uncertainty(
    model,
    input_only.inputs,
    include_model_uncertainty=True,
    quantile_levels=[0.05, 0.95],
)
print(predictive.mean, predictive.input_variance, predictive.conditional_variance)
print(predictive.variance, predictive.quantiles)
```

`input_only.inputs` を渡すと同じ入力シナリオを再評価できます。
`variance` は `input_variance + conditional_variance` であり、ランダムな一入力の応答の周辺分散です。
`quantiles` はGaussian周辺混合分布の分位点です。同時軌道や平均応答の事後区間ではありません。
観測値の変動を対象にする場合は、対応モデルで `observation_noise=True` も指定します。
複数出力の場合は対象を `output_index` で明示します。学習回数・標本数は説明用の値です。

## 製造プロセスへの適用

Notebook 101 の合成公差設計では、温度・圧力の偏差分布を定義し、二次応答の平均・分散を多項式カオスと求積で照合する。規格超過確率は独立MCで評価し、Wilson区間を併記する。公差を変更した場合は入力分布を変更する。実測データによるモデル校正や公差費用の評価は別途必要である。

## モデル横断の利用条件

局所時系列GP、時系列SVGP、状態空間Matérn GP、PhysicsMean付きGP、混合変数GP、マルチフィデリティGPの周辺モーメントを共通APIで検証した。カテゴリ・フィデリティの固定には assemble_inputs を利用する。ランダム時刻の周辺分散と軌道平均の分散は異なり、後者は同時事後共分散 K に対して重み w の二次形式 w^T K w を計算する。

## 希少事象の推定精度と区間

[保存済み比較結果](../../benchmarks/uq/reliability-results.json) は標準正規分布の上側確率を4096標本・32シードで推定した結果である。閾値4（真値約3.17e-5）では通常MCの32回中28回がゼロ推定となり、RMSEは8.08e-5であった。平均4の正規提案分布を用いた重要度サンプリングではRMSEが1.13e-6、95%区間の経験被覆率は29/32となった。一方、閾値2に対する平均6の提案ではRMSEが0.0309（真値0.02275）、経験被覆率は19/32であり、過度なシフトは悪化を招いた。全重みに対するESSと故障事象の推定精度は別の診断量である。提案選択、区間の妥当性や実機故障確率の校正を保証するものではない。
