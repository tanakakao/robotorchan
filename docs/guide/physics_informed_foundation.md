# Physics-informed GP の基礎

物理式を既存の GP に組み込むためのコンポーネントです。専用の GP、Study、
Optimizer は必要ありません。設計上の境界は
[開発設計](../../docs-internal/architecture/physics-informed-extension.md) を参照してください。

## 物理平均関数と残差

物理入力を u、決定論的な物理式を g(u)、未知のモデル誤差を δ(u) とすると、
f(u)=g(u)+δ(u) と表現できます。δ にゼロ平均 GP を仮定すれば、f の事前平均は
g、共分散は残差カーネルです。固定物理式の誤差やパラメータ不確実性を
自動的に積分しているわけではありません。

```python
import torch
from robotorchan.models import SingleTaskGP
from robotorchan.physics import PhysicsMean

X = torch.linspace(0.0, 1.0, 8, dtype=torch.double).unsqueeze(-1)
Y = 2.0 * X + 0.1 * torch.sin(5.0 * X)
model = SingleTaskGP(
    X, Y,
    mean_module=PhysicsMean(lambda u: 2.0 * u[..., 0]),
    outcome_transform=None,
)
model.fit()
posterior = model.posterior(X)
```

PhysicsMean の関数は (..., n, d) を受け取り (..., n) を返します。
単一出力、入力と同じ dtype/device が契約です。微分可能な torch 演算を使ってください。

## 物理座標とモデル座標

入力正規化 x=(u-a)/b、出力標準化 z=(y-m)/s の場合、GP 内部の平均は
(g(a+b*x)-m)/s です。AffinePhysicsCoordinates はこの逆入力変換と順出力変換だけを行い、
BoTorch の InputTransform/OutcomeTransform 自体は置き換えません。

```python
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from robotorchan.physics import AffinePhysicsCoordinates

X = torch.linspace(10.0, 30.0, 8, dtype=torch.double).unsqueeze(-1)
Y = 2.0 * X + 3.0 + 0.1 * torch.sin(X)
bounds = torch.stack([X.min(0).values, X.max(0).values])
coordinates = AffinePhysicsCoordinates(
    input_offset=bounds[0], input_scale=bounds[1] - bounds[0],
    output_offset=Y.mean(), output_scale=Y.std(),
)
model = SingleTaskGP(
    X, Y,
    mean_module=PhysicsMean(lambda u: 2.0 * u[..., 0] + 3.0,
                            coordinates=coordinates),
    input_transform=Normalize(d=1, bounds=bounds),
    outcome_transform=Standardize(m=1),
)
```

この例では非退化の単一出力データを使用します。BoTorch の変換と同じ固定統計量を
設定する責任は利用者にあります。データ更新時に統計量を再推定する場合は両者を
再構築してください。デフォルトの Standardize を無意識に使用しないでください。
非線形変換、部分次元の正規化、複数出力固有の変換、変換付き変分学習は未検証です。
変分 GP では当面は恒等座標か手動前処理を使います。

## 物理パラメータ

PhysicalParameter は固定値または学習可能なスカラーです。有限の下限・上限を
GPyTorch の制約で表現し、事前分布は物理値上に登録します。既存の MLL 最適化は
登録された prior を利用します。これは MAP 型の点推定であり、事後分布推定ではありません。

```python
from gpytorch.module import Module
from gpytorch.priors import GammaPrior
from robotorchan.physics import PhysicalParameter

class PhysicalLaw(Module):
    def __init__(self):
        super().__init__()
        self.rate = PhysicalParameter(
            2.0, trainable=True, lower=0.0, prior=GammaPrior(2.0, 1.0)
        )

    def forward(self, u):
        return self.rate() * u[..., 0]

mean = PhysicsMean(PhysicalLaw())
```

物理式を torch.nn.Module として定義すると、パラメータとバッファはモデルに登録されます。
GPyTorch の prior を利用する例では gpytorch.module.Module を使います。
state_dict は同じ構造を再構築して読み込みます。任意の Python 関数そのものを
state_dict が保存するわけではありません。固定パラメータはバッファとして保持されます。

## 無次元特徴量

正の物理変数 u_j と同じ単位の基準量 r_j を用いて、
各特徴を Π_j (u_j/r_j)^(a_ij) と定義できます。DimensionlessFeatures は
基準量と指数行列からこの変換を計算します。単位の自動推論や Buckingham π 群の
自動発見は行いません。物理平均の内部で使うか、前処理として利用してください。

## 外部シミュレータ

SimulatorAdapter は微分不可能な外部計算を物理座標上で点ごとに評価します。
コールバックは CPU tensor を受け取り有限なスカラーを返します。
勾配付き入力は拒否します。GP 平均関数としては使わず、シミュレータの評価データを
既存 GP やマルチフィデリティ GP に渡してください。

## 制限事項と次の段階

この基盤は単一出力・固定アフィン座標を対象とします。一般の多出力物理平均、
自動変換同期、未知物理パラメータの完全ベイズ推論、乗法的残差の非ガウス事後分布は
後続の設計対象です。物理知識が正しいことや外挿性能の改善を保証するものではありません。
