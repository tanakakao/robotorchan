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

## 最小例：局所微分と大域分散寄与を比較する

[UQの最小例](34_uncertainty_quantification.md)と同じ独立一様入力・線形応答を使います。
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

[UQのGP例](34_uncertainty_quantification.md#学習済みgpで予測不確実性を含める)を
実行した後、同じ `model` と `input_law` を直接渡せます。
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

## 指標の選択と解釈

Notebook 102 では独立入力の交互作用を一次・全効果Sobol指標で比較する。相関0.8の標準Gaussian入力で応答が第一座標のみの場合、Shapley効果の解析値は (0.68, 0.32) となる。第二座標の寄与は相関による情報であり、介入効果ではない。GP事後感度の箱ひげ図は共同事後標本から計算し、積分誤差の標準誤差を別途表示する。有限標本の推定値は負になることがある。

## 参照問題による定量検証

[独立入力の比較結果](../../benchmarks/uq/reference-results.json) ではIshigami関数について3シードで比較した。N=4096の一次・全効果平均絶対誤差はMCで0.01215・0.00800、QMCで0.00356・0.000286、SALibで0.000593・0.000307。SALibの計測時間はブートストラップ込みであるため、直接の速度優位性は主張しない。

[事後感度の比較結果](../../benchmarks/uq/reliability-results.json) では独立標準Gaussian係数の線形ランダム関数を用い、真の一次・全効果分布をBeta(1/2, 1/2)とした。16シード・512経路・4積分反復で、N=32から128へ増やすと一次指標の平均積分標準誤差は0.01257から0.00214に低下し、平均事後標準偏差は約0.35でほぼ一定であった。名目95%区間に含まれる解析的事後確率質量は0.913から0.949へ近づいた。これは特定の解析参照モデルでの事後確率質量であり、一般GPの頻度論的被覆保証ではない。
