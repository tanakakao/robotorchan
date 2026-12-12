# Bayesian calibration 利用ガイド

[理論](../theory/physics_calibration.md)では逆問題、GP 残差の周辺化、
事後推論、識別可能性と不確実性伝播を説明します。

## 校正問題の構築

単一応答の物理モデルとゼロ平均 GP 残差を組み合わせます。
入力は (n, d)、観測は (n,) です。ノイズは標準偏差ではなく分散を指定します。
次の例では傾きと残差の対数分散を同時推定します。

```python
import torch
from robotorchan.physics import (
    GaussianCalibration,
    calibration_laplace,
    calibration_predictive_moments,
    fit_calibration_map,
)

x = torch.linspace(0, 1, 10, dtype=torch.double).unsqueeze(-1)
y = 2 * x[:, 0] + 0.1 * torch.sin(5 * x[:, 0])


def physical_model(inputs, theta):
    return theta[0] * inputs[:, 0]


def covariance(left, right, theta):
    distance = torch.cdist(left, right).square()
    return theta[1].exp() * (-distance / 0.18).exp()


def log_prior(theta):
    return -0.5 * ((theta - theta.new_tensor([1.0, -3.0])) ** 2).sum()


problem = GaussianCalibration(x, y, physical_model, covariance, 0.01, log_prior)
result = fit_calibration_map(problem, x.new_tensor([1.0, -3.0]))
posterior = calibration_laplace(problem, result.mode)
draws = posterior.sample((128,))
test_x = torch.linspace(0, 1, 20, dtype=x.dtype).unsqueeze(-1)
moments = calibration_predictive_moments(
    lambda theta: problem.conditional_prediction(test_x, theta), draws
)
```

MAP の勾配ノルムを確認してください。Laplace は正定値曲率を要求し、
非正定値の場合は例外となります。正定値でも近似精度は保証されません。
カーネルは密な正定値観測共分散を構成できる必要があります。
予測共分散が特異になる重複点などは現在の条件付き予測の対象外です。

## 推論方式と診断

| API | 用途・注意 |
| --- | --- |
| fit_calibration_map | 微分可能な対数密度の点推定 |
| calibration_laplace | 内部停留点の局所ガウス近似 |
| sample_calibration_mcmc | 勾配不要の Metropolis 法。提案尺度を調整する |
| fit_calibration_variational | 対角ガウス近似。相関や多峰性に注意 |
| calibration_split_rhat | 古典的 split R-hat。収束を保証しない |
| calibration_identifiability | 平均応答の局所感度 SVD |
| calibration_prior_sensitivity | 代替事前分布ごとの MAP |
| calibration_posterior_sensitivity | 代替事前分布ごとの事後標本 |
| sample_calibration_prediction | 混合予測分布の同時標本 |

MCMC の initial は (chains, parameters) または (parameters,) です。
出力標本は (chains, draws, parameters) です。異なる初期値の複数チェーン、
受容率、トレース、事前分布感度を確認します。
VI の ELBO 履歴は定数項を省略した相対値です。
推論法の選択は計算時間だけでなく事後分布の形状も考慮します。

PhysicalParameter.value_from_raw は状態を変更せず物理値へ変換し、
raw_log_prior は登録済み物理 prior に変換 Jacobian を加えます。
非制約座標の MAP と物理座標の MAP は区別します。
推論コールバックでモジュールの状態を上書きしないでください。

## 既存 GP・BO・AL との接続

校正点推定を固定した物理平均を既存 SingleTaskGP に渡す方法は
[基礎ガイド](physics_informed_foundation.md)と同じです。
物理単位を維持する場合は outcome_transform=None とし、
標準化する場合は対応する座標変換を用います。

```python
from botorch.acquisition.analytic import LogExpectedImprovement, PosteriorStandardDeviation
from gpytorch.kernels import RBFKernel
from robotorchan.models import SingleTaskGP
from robotorchan.physics import PhysicsMean

estimate = result.mode.detach()
model = SingleTaskGP(
    train_X=x,
    train_Y=y.unsqueeze(-1),
    train_Yvar=torch.full_like(x, 0.01),
    mean_module=PhysicsMean(lambda inputs: estimate[0] * inputs[..., 0]),
    covar_module=RBFKernel(),
    outcome_transform=None,
)
model.fit()
bo = LogExpectedImprovement(model, best_f=y.max())
al = PosteriorStandardDeviation(model)
```

この例は点推定を固定する plug-in 方式です。残差カーネルは再学習され、
校正パラメータの事後分布全体を BoTorch posterior に渡すものではありません。
同じデータによる校正と残差学習は完全ベイズ推論と同等ではなく、
予測不確実性を過小評価し得ます。
混合分布の標本とモーメントは別の校正 API で利用できますが、
任意の既存獲得関数、fantasize、Study との直接互換を保証しません。
パラメータ情報獲得を目的とする AL は応答の分散探索とは区別します。

## 適用上の限界

局所感度のランクだけでは GP 残差との交絡を解消できません。
代替事前分布、独立測定、外挿検証を併用してください。
一般の非ガウス尤度、多出力校正、HMC/NUTS、完全共分散 VI は
現時点の専用校正 API の対象外です。
