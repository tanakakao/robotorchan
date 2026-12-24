# UQ・感度分析 Quickstart

最初に [Installation](installation.md) で環境を準備してください。
以下の例を上から順に実行します。モデルはBoTorch互換の既存クラスを直接利用し、
UQ・感度分析のための専用モデルやFactoryは不要です。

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

## 最小例：局所微分と大域分散寄与を比較する

前半のUQの最小例と同じ独立一様入力・線形応答を使います。
局所微分は $(2,1)$、DGSMは $(4,1)$、一次・全効果Sobol指標は両方とも $(0.8,0.2)$ です。
DGSMは各変数の微分二乗の平均であり、分散寄与率ではありません。

```python
import torch
from torch.distributions import Uniform
from robotorchan.sensitivity import dgsm, local_sensitivity, sobol_indices

low = torch.tensor(0.0, dtype=torch.double)
high = low.new_tensor(1.0)
input_law = [Uniform(low, high), Uniform(low, high)]


def response(X):
    return 2 * X[:, 0] + X[:, 1]


point = low.new_tensor([0.5, 0.5])
gradient = local_sensitivity(response, point)
derivatives = dgsm(response, input_law, n_samples=64, seed=17)
sobol = sobol_indices(response, input_law, n_samples=1024, method="qmc", seed=17)

print(gradient, derivatives.indices)
print(sobol.first_order, sobol.total_order, sobol.n_evaluations)
```

Sobolの `n_samples` は基準行列一つの行数です。$d$ 入力では全体で
$N(d+2)$ 回の応答評価を行います。有限標本誤差は残るため一次・全効果の
推定値が解析値と完全に一致する必要はありません。

## 学習済みGPに適用する

上のGP例で学習した `model` と、同じ分布を表す `input_law` を直接渡せます。
モデルの再ラップやFactoryは不要です。

```python
from robotorchan.sensitivity import local_sensitivity, sobol_indices

model.eval()
gp_gradient = local_sensitivity(model, train_X.new_tensor([0.5, 0.5]))
gp_sobol = sobol_indices(model, input_law, n_samples=64, seed=17)
print(gp_gradient, gp_sobol.first_order, gp_sobol.total_order)
```

ここでの対象はGPの事後平均です。事後関数の不確実性を含む感度には
`posterior_sobol_indices` を利用し、共同事後標本に対応するモデルと積分点数の上限を確認します。
カテゴリや離散フィデリティは局所微分の `dims` から除外し、中心差分では両側の摂動が合法かを確認します。
相関入力の寄与帰属に独立入力Sobol指標を用いず、対応するGaussian入力などでは
`shapley_effects` を検討してください。

## 次に読む資料

- UQ: [理論](../theory/34_uncertainty_quantification.md)・[実装](../guide/34_uncertainty_quantification.md)・[Notebook 101](../../examples/notebooks/101_uncertainty_quantification.ipynb)
- 感度分析: [理論](../theory/35_sensitivity_analysis.md)・[実装](../guide/35_sensitivity_analysis.md)・[Notebook 102](../../examples/notebooks/102_sensitivity_analysis.ipynb)
- UQ能動学習・ロバストBO: [実装](../guide/36_uq_active_learning_robust_bo.md)・[Notebook 103](../../examples/notebooks/103_uq_active_learning_robust_bo.ipynb)
